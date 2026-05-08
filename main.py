import os, sys
from random import randint

# Import numpy and matplotlib
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from tqdm import tqdm

from blond.plots.plot_beams import plot_long_phase_space

from blond.beam.beam import Beam, Proton
from blond.beam.distributions import bigaussian
from blond.beam.profile import Profile, CutOptions

from blond.input_parameters.ring import Ring
from blond.input_parameters.rf_parameters import RFStation

from blond.trackers.tracker import FullRingAndRF, RingAndRFTracker

this_directory = os.path.dirname(os.path.realpath(__file__)) + "/"
os.makedirs(this_directory + "./output_files", exist_ok=True)

#-----------------------------------------------------------------
# Initialize Parameters ------------------------------------------
#-----------------------------------------------------------------
# Ring
C = 3834               # [m]
E_s = 275e9            # [eV]
gamma_t = 24.64        # [-]
alpha = 1 / gamma_t**2 # [-]
n_turns = int(1e6)
n_turns_plt = int(n_turns/10)
RING = Ring(C,alpha,E_s,Proton(),n_turns=n_turns)
print(f"Synchronous energy is {RING.energy[0,0]*1e-9:.1f} GeV")

#-----------------------------------------------------------------
# RF Systems ------------------------------------------
#-----------------------------------------------------------------
t_h315  = np.array([0/13, 2/13, 3/13])*n_turns
t_h630  = np.array([0/13, 1/13, 3/13, 4/13, 6/13, 9/13])*n_turns
t_h1260 = np.array([0/13, 4/13, 6/13])*n_turns
t_h2520 = np.array([0/13, 7/13, 9/13])*n_turns
t_h7560 = np.array([0/13, 9/13, 11/13, 1])*n_turns

v_h315  = np.array([600,600,0.01])*1e3
v_h630  = np.array([0.01,0.01,600,600,0.01,0.01])*1e3
v_h1260 = np.array([0.01,0.01,600])*1e3
v_h2520 = np.array([0.01,0.01,6000])*1e3
v_h7560 = np.array([0.01,0.01,6000,20000])*1e3

t_prog = np.arange(0,n_turns+1)
v_h315  = np.interp(t_prog,t_h315,v_h315)
v_h630  = np.interp(t_prog,t_h630,v_h630)
v_h1260 = np.interp(t_prog,t_h1260,v_h1260)
v_h2520 = np.interp(t_prog,t_h2520,v_h2520)
v_h7560 = np.interp(t_prog,t_h7560,v_h7560)

plt.plot(t_prog,v_h315, label="315")
plt.plot(t_prog,v_h630, label="630")
plt.plot(t_prog,v_h1260, label="1260")
plt.plot(t_prog,v_h2520, label="2520")
plt.plot(t_prog,v_h7560, label="7560")
plt.legend()
plt.title("Voltage Program")
plt.savefig("./voltage_program.png")
plt.close()

# RF Station
h315      = 315  ; h630      = 630  ; h1260      = 1260 ; h2520      = 2520 ; h7560      = 7560
phi_rf315 = np.pi; phi_rf630 = 0    ; phi_rf1260 = 0    ; phi_rf2520 = np.pi; phi_rf7560 = np.pi

RF_STATION = RFStation(RING,
                       [h315,h630,h1260,h2520,h7560],
                       [v_h315,v_h630,v_h1260,v_h2520,v_h7560],
                       [phi_rf315,phi_rf630,phi_rf1260,phi_rf2520,phi_rf7560],
                       n_rf=5)

frev = 1/RF_STATION.t_rev[0]
frf_h315 = frev*h315; frf_h630 = frev*h630; frf_h1260 = frev*h1260; frf_h2520 = frev*h2520; frf_h7560 = frev*h7560

print()
print(f"RF voltage is {RF_STATION.voltage[0,0]*1e-6:.1f} MV")
print(f"Frev : {frev:.1f}")
print(f"RF Frequencies (MHz) : {frf_h315/1e6:.1f}, {frf_h630/1e6:.1f}, {frf_h1260/1e6:.1f}, {frf_h2520/1e6:.1f}, {frf_h7560/1e6:.1f}")
print()
w_sync = RF_STATION.omega_s0[0]
print(f"Synchrotron Frequency : {w_sync/(2*np.pi)} Hz")

#-----------------------------------------------------------------
# Initialize And Plot Beam ---------------------------------------
#-----------------------------------------------------------------
bunch_intensity = 19.1e10
n_macroparticles = 10000           # Number of macroparticles per bunch [-]
bucket_length = 1/frf_h315

beam = Beam(RING, n_macroparticles, bunch_intensity)
bigaussian(RING, RF_STATION, beam, sigma_dt=0.001*bucket_length, sigma_dE=0.0002*E_s, seed=randint(0,10000))
profile = Profile(beam,cut_options=CutOptions(cut_left=-bucket_length, cut_right=bucket_length,n_slices=1000))

#-----------------------------------------------------------------
# Tracking Etc ---------------------------------------------------
#-----------------------------------------------------------------
rftracker = RingAndRFTracker(RF_STATION, beam=beam, solver="simple", cavity_feedback=None, profile=profile, interpolation=True)
full_tracker = FullRingAndRF([rftracker])

map_ = ([profile] + [full_tracker])

# Tracking
de_crop = 0.0025
for i in range(n_turns):

    for m in map_:
        m.track()

    if i % n_turns_plt == 0:
        print(f"Turn : {i}")
        plot_long_phase_space(RING,RF_STATION,beam,-bucket_length/2,bucket_length/2,-de_crop*E_s,de_crop*E_s,xunit='s',separatrix_plot=True,dirname=this_directory+"./output_files/",fig_name=f"turn_{i}")
