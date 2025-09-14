#!/usr/bin/env python3
import time
import numpy as np
import mujoco
import mujoco.viewer
import matplotlib.pyplot as plt

MODEL_PATH = "2D_simple_pendulum.xml"   # your XML file

start = time.time()
t_value = 0
value = []
time_value = []
velocity_value = []
control = []
time.time()

# --- PID gains (tune these) ---
Kp, Ki, Kd = 30.0, 2.0, 3.0
theta_ref = np.pi                         # upright

# --- Setup model, data, timing ---
model = mujoco.MjModel.from_xml_path(MODEL_PATH)
data  = mujoco.MjData(model)
dt = model.opt.timestep

# Control limits (fallback if not set in XML)
if model.nu >= 1 and model.actuator_ctrlrange.size >= 2:
    umin, umax = model.actuator_ctrlrange[0]
    if umin == umax == 0.0:  # unset in some models
        umin, umax = -5.0, 5.0
else:
    umin, umax = -5.0, 5.0

# Helpers
def wrap(a):
    """Wrap angle to [-pi, pi]."""
    return (a + np.pi) % (2*np.pi) - np.pi

integral = 0.0

# --- Viewer + control loop ---PI
with mujoco.viewer.launch_passive(model, data) as viewer:

    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    viewer.cam.azimuth = 90            # rotate around z (deg)
    # viewer.cam.elevation = -2          # raise the view (e.g., -20 -> -5)
    viewer.cam.distance = 8.0          # zoom distance
    viewer.cam.lookat[:] = [0.0, 0.0, 1.5] 

    while viewer.is_running() and time.time() - start <= 5:
        step_start = time.time()

        # State
        theta     = data.qpos[0]     # hinge angle (rad)
        theta_dot = data.qvel[0]     # hinge rate (rad/s)

        # PID
        e = wrap(theta_ref - theta)#error
        integral += e * dt
        u = Kp*e + Ki*integral + Kd*(-theta_dot)
        data.ctrl[0] = float(np.clip(u, umin, umax))#y - aixs x - aixs(append accummulate dt) 
       
        # Step and render
        mujoco.mj_step(model, data)
        viewer.sync()

        # Pace to (approximately) real time(smoothing)
        t_remain = dt - (time.time() - step_start)
        if t_remain > 0:
            time.sleep(t_remain)

        value.append(theta)
        t_value = t_value + dt
        time_value.append(t_value)
        velocity_value.append(theta_dot)
        control.append(data.ctrl[0])


    plt.figure(figsize=(20, 12))
    # plt.title("PID")
    plt.subplot(1,3,1)
    

    plt.xlabel("time",fontsize = 15)
    plt.ylabel("value",fontsize = 15)
    plt.plot(time_value,value,color = "red",linewidth = 3)
    plt.legend(["theta"],fontsize = 15)

    plt.subplot(1,3,2)
    plt.xlabel("time",fontsize = 15)
    plt.ylabel("velocity",fontsize = 15)
    plt.plot(time_value,velocity_value,color = "green",linewidth = 3)
    plt.legend(["veolcity"],fontsize = 15)

    plt.subplot(1,3,3)
    plt.xlabel("time",fontsize = 15)
    plt.ylabel("control",fontsize = 15)
    plt.plot(time_value,control,linewidth = 3)
    plt.legend(["control"],fontsize = 15)
    # plt.show()
    plt.tight_layout()
    plt.savefig("PID")


