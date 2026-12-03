"""Write supernova/model.sdf from the derived geometry (see supernova_meshes.py) and the propulsion model below.

Usage: python supernova_sdf.py <dump dir>/derived.json <output model.sdf>
"""
import json, math, sys

derived = json.load(open(sys.argv[1]))
OUT = sys.argv[2]

# ---- propulsion model (see model.config / SCENARIOS.md for the derivation) ----
RHO = 1.2041
OMEGA_MAX = 1250.0          # rad/s at full throttle (~11.9k RPM loaded, 900KV on 6S with 10x4.5x3)
R_CP = 0.095                # 0.75 R of a 10" (0.127 m radius) propeller
A0, CLA = 0.3, 4.25         # same aerofoil model as the ArduPilot Iris
CL = A0 * CLA
AUW = derived['real_auw_kg']
HOVER = 0.207               # MOT_THST_HOVER learned on the real vehicle
T_MAX = AUW * 9.80665 / (4 * HOVER)
Q_OVER_T = 0.018            # m, propeller torque/thrust ratio (Cq*D/Ct of a 10x4.5 tri-blade)
AREA = T_MAX / (3 * 0.5 * RHO * (OMEGA_MAX * R_CP) ** 2 * CL)
CDA = (Q_OVER_T / R_CP) * CL / A0
Q_MAX = Q_OVER_T * T_MAX
ROTOR_IZZ, ROTOR_IXX = 8.1e-5, 4.2e-5
DAMPING = 1e-4
P_GAIN = 0.03               # P*dt/Izz = 0.74 < 2: stable at the 2 ms physics step
MULTIPLIER = round(OMEGA_MAX + (DAMPING * OMEGA_MAX + Q_MAX) / P_GAIN)
CMD_MAX = 1.2
print(f'T_max {T_MAX:.2f} N/rotor, area {AREA:.6f} m^2, cda {CDA:.3f}, Q_max {Q_MAX:.3f} N.m, multiplier {MULTIPLIER}')

# rotor index = SERVO output (ARM-ASM:N in the CAD), ArduPilot Quad-X motor, spin (+1 CCW seen from above)
ROTORS = [('ARM-ASM:1', 'motor 4, rear right', -1), ('ARM-ASM:2', 'motor 1, front right', 1),
          ('ARM-ASM:3', 'motor 2, rear left', 1), ('ARM-ASM:4', 'motor 3, front left', -1)]
NESTED = 'airframe'
f6 = lambda v: ('%.4f' % v).rstrip('0').rstrip('.') if abs(v) > 1e-9 else '0'

surface = '''          <surface>
            <contact>
              <ode>
                <max_vel>100.0</max_vel>
                <min_depth>0.001</min_depth>
              </ode>
            </contact>
            <friction>
              <ode>
                <mu>100000.0</mu>
                <mu2>100000.0</mu2>
              </ode>
            </friction>
          </surface>'''


def material(r, g, b, metal=0.2, rough=0.6):
    return f'''          <material>
            <ambient>{r} {g} {b} 1</ambient>
            <diffuse>{r} {g} {b} 1</diffuse>
            <specular>0.2 0.2 0.2 1</specular>
            <pbr>
              <metal>
                <metalness>{metal}</metalness>
                <roughness>{rough}</roughness>
              </metal>
            </pbr>
          </material>'''


VISUALS = [('carbon', (0.05, 0.05, 0.05), 0.3, 0.4), ('printed', (0.12, 0.12, 0.13), 0.0, 0.8),
           ('metal', (0.6, 0.6, 0.62), 0.9, 0.3), ('motors', (0.15, 0.2, 0.3), 0.8, 0.35),
           ('electronics', (0.1, 0.3, 0.15), 0.2, 0.6), ('battery', (0.15, 0.25, 0.7), 0.1, 0.5)]

com = derived['base_com']; I = derived['base_inertia']
o = []
w = o.append
w(f'''<?xml version='1.0'?>
<sdf version="1.9">
  <!--
    SUPERNOVA-FRAME_CBR2026 quadcopter (ArduCopter 4.6, Quad-X) with the ArduPilot Gazebo plugin.
    Meshes are exported from the Fusion design (meshes/, metres, base_link frame: X forward, Y left, Z up,
    origin at the centre of the four motor axes, at the flight controller board height).
    Mass properties come from the real component masses placed at their CAD positions; the propulsion model is
    scaled so that full throttle gives {T_MAX:.1f} N per rotor, matching the hover thrust learned on the real vehicle
    (MOT_THST_HOVER 0.207 at {AUW:.2f} kg). See model.config for the derivation.
  -->
  <model name="supernova">

    <model name='{NESTED}'>
      <pose>0 0 0 0 0 0</pose>

      <include>
        <uri>model://grenade</uri>
        <name>B1</name>
        <pose>0.075 0.0105 -0.06 1.5707 0 0</pose>
      </include>

      <include>
        <uri>model://fog_generator</uri>
        <name>fog_emitter</name>
        <pose>0.075 0.0105 -0.06 0 0 0</pose>
      </include>

      <joint name="fog_joint" type="fixed">
          <parent>B1::link</parent>
          <child>fog_emitter::fog_link</child>
      </joint>

      <!-- gz topic -t /supernova_{{N}}/drop -m gz.msgs.Empty -p "" -->
      <plugin
        filename="gz-sim-detachable-joint-system"
        name="gz::sim::systems::DetachableJoint">
        <parent_link>base_link</parent_link>
        <child_model>B1</child_model>
        <child_link>link</child_link>
        <topic>/supernova/drop</topic>
      </plugin>

      <link name='base_link'>
        <enable_wind>true</enable_wind>
        <velocity_decay>
          <linear>0.0</linear>
          <angular>0.0</angular>
        </velocity_decay>
        <!-- {derived['base_mass']:.4f} kg: the real {AUW:.3f} kg AUW minus the rotors, imu_link and the d435 include (0.19 kg in its SDF) -->
        <inertial>
          <pose>{f6(com[0])} {f6(com[1])} {f6(com[2])} 0 0 0</pose>
          <mass>{derived['base_mass']:.4f}</mass>
          <inertia>
            <ixx>{I[0][0]:.6f}</ixx>
            <ixy>{I[0][1]:.6f}</ixy>
            <ixz>{I[0][2]:.6f}</ixz>
            <iyy>{I[1][1]:.6f}</iyy>
            <iyz>{I[1][2]:.6f}</iyz>
            <izz>{I[2][2]:.6f}</izz>
          </inertia>
        </inertial>
        <!-- Plates, flight stack, Jetson and battery -->
        <collision name='base_collision'>
          <pose>0.0326 0 0.002 0 0 0</pose>
          <geometry>
            <box>
              <size>0.357 0.126 0.116</size>
            </box>
          </geometry>
{surface}
        </collision>''')
GEAR = [(-0.134, -0.1588), (0.1314, -0.1702), (-0.133, 0.1604), (0.1361, 0.1686)]
for i, (x, y) in enumerate(GEAR):
    w(f'''        <collision name='landing_gear_{i}_collision'>
          <pose>{x} {y} -0.0574 0 0 0</pose>
          <geometry>
            <box>
              <size>0.054 0.057 0.096</size>
            </box>
          </geometry>
{surface}
        </collision>''')
for name, (r, g, b), metal, rough in VISUALS:
    w(f'''        <visual name='{name}_visual'>
          <geometry>
            <mesh>
              <uri>model://supernova/meshes/supernova_{name}.stl</uri>
            </mesh>
          </geometry>
{material(r, g, b, metal, rough)}
        </visual>''')
w(f'''        <!-- Forward-looking D435 at the nose (visual only: the simulated camera is the d435 include below) -->
        <visual name='front_d435_visual'>
          <pose>0.2385 0.0005 0.0001 1.5708 0 1.5708</pose>
          <geometry>
            <mesh>
              <uri>model://d435/meshes/realsense_d435.stl</uri>
            </mesh>
          </geometry>
{material(0.6, 0.6, 0.62, 0.8, 0.4)}
        </visual>
      </link>
      <link name='imu_link'>
        <inertial>
          <pose>0 0 0 0 0 0</pose>
          <mass>0.015</mass>
          <inertia>
            <ixx>0.000001</ixx>
            <ixy>0</ixy>
            <ixz>0</ixz>
            <iyy>0.000001</iyy>
            <iyz>0</iyz>
            <izz>0.000001</izz>
          </inertia>
        </inertial>
        <sensor name="imu_sensor" type="imu">
          <pose degrees="true">0 0 0 180 0 0</pose>
          <always_on>1</always_on>
          <update_rate>1000.0</update_rate>
        </sensor>
      </link>
      <joint name='imu_joint' type='revolute'>
        <child>imu_link</child>
        <parent>base_link</parent>
        <axis>
          <xyz>0 0 1</xyz>
          <limit>
            <lower>0</lower>
            <upper>0</upper>
            <effort>0</effort>
            <velocity>0</velocity>
          </limit>
          <dynamics>
            <damping>1.0</damping>
          </dynamics>
        </axis>
      </joint>''')
for i, (arm, label, spin) in enumerate(ROTORS):
    x, y, z = derived['rotors'][arm]
    mesh = 'ccw' if spin > 0 else 'cw'
    color = '0 0.4 1 1' if spin > 0 else '0 0.8 0.2 1'
    w(f'''      <!-- rotor_{i}: {arm} in the CAD, SERVO{i + 1}, ArduPilot {label}, {'CCW' if spin > 0 else 'CW'} -->
      <link name='rotor_{i}'>
        <pose>{f6(x)} {f6(y)} {f6(z)} 0 0 0</pose>
        <!-- XING2 3110 bell (0.032 kg) + HQProp 10x4.5x3 (0.014 kg) -->
        <inertial>
          <pose>0 0 -0.0107 0 0 0</pose>
          <mass>0.046</mass>
          <inertia>
            <ixx>{ROTOR_IXX:.1e}</ixx>
            <ixy>0</ixy>
            <ixz>0</ixz>
            <iyy>{ROTOR_IXX:.1e}</iyy>
            <iyz>0</iyz>
            <izz>{ROTOR_IZZ:.1e}</izz>
          </inertia>
        </inertial>
        <collision name='rotor_{i}_collision'>
          <pose>0 0 0 0 0 0</pose>
          <geometry>
            <cylinder>
              <length>0.005</length>
              <radius>0.127</radius>
            </cylinder>
          </geometry>
          <surface>
            <contact>
              <ode/>
            </contact>
            <friction>
              <ode/>
            </friction>
          </surface>
        </collision>
        <visual name='rotor_{i}_visual'>
          <pose>0 0 0 0 0 0</pose>
          <geometry>
            <mesh>
              <uri>model://supernova/meshes/supernova_prop_{mesh}.stl</uri>
            </mesh>
          </geometry>
          <material>
            <ambient>{color}</ambient>
            <diffuse>{color}</diffuse>
            <specular>0.5 0.5 0.5 1</specular>
          </material>
        </visual>
        <gravity>1</gravity>
        <velocity_decay/>
        <self_collide>0</self_collide>
      </link>
      <joint name='rotor_{i}_joint' type='revolute'>
        <child>rotor_{i}</child>
        <parent>base_link</parent>
        <axis>
          <xyz>0 0 1</xyz>
          <limit>
            <lower>-1e+16</lower>
            <upper>1e+16</upper>
          </limit>
          <dynamics>
            <damping>{DAMPING}</damping>
          </dynamics>
        </axis>
        <physics>
          <ode>
            <implicit_spring_damper>1</implicit_spring_damper>
          </ode>
        </physics>
      </joint>''')
w('''
      <!-- RGBD_CAMERA_BEGIN -->
      <!-- Downward D435 under the camera plate (its pitch comes from the scenario's camera_pitch) -->
      <include>
        <uri>model://d435</uri>
        <name>d435</name>
        <pose>0.1725 0 -0.033 0 <!--CAMERA_PITCH_PLACEHOLDER--> 0</pose>
      </include>
      <joint name="CameraJoint" type="fixed">
        <parent>base_link</parent>
        <child>d435::base_footprint</child>
      </joint>
      <!-- RGBD_CAMERA_END -->

      <!-- THERMAL_CAMERA_BEGIN -->
      <include>
        <uri>model://sensor_thermal_camera</uri>
        <name>simple_thermal_camera</name>
        <pose>0.1725 0 -0.06 3.1415 1.5707 0</pose>
      </include>
      <joint name="ThermalCameraJoint" type="fixed">
        <parent>base_link</parent>
        <child>simple_thermal_camera::thermal_cam/base_link</child>
      </joint>
      <!-- THERMAL_CAMERA_END -->

      <!-- LIDAR_BEGIN -->
      <include>
        <uri>model://sensor_lidar</uri>
        <name>simple_lidar</name>
        <pose>0 0 0.075 0 0 0</pose>
      </include>
      <joint name="LidarJoint" type="fixed">
        <parent>base_link</parent>
        <child>simple_lidar::lidar/base_link</child>
      </joint>
      <!-- LIDAR_END -->

    </model>

    <!-- plugins -->
    <plugin
      filename="gz-sim-particle-emitter-system"
      name="gz::sim::systems::ParticleEmitter">
    </plugin>
    <plugin filename="gz-sim-joint-state-publisher-system"
      name="gz::sim::systems::JointStatePublisher">
    </plugin>
''')
w(f'''    <!-- Propellers: three blade elements per rotor at 0.75 R, 120 deg apart, moving tangentially in the spin direction.
         Thrust per rotor = 3 * 0.5 * rho * (omega * {R_CP})^2 * area * cla * a0 -> {T_MAX:.1f} N at {OMEGA_MAX:.0f} rad/s.
         cda sets the propeller torque to {Q_OVER_T} m * thrust (yaw authority). -->''')
for i, (arm, label, spin) in enumerate(ROTORS):
    for k in range(3):
        th = math.radians(120 * k)
        cp = (R_CP * math.cos(th), R_CP * math.sin(th), 0)
        fw = (-spin * math.sin(th), spin * math.cos(th), 0)
        w(f'''    <plugin filename="gz-sim-lift-drag-system"
        name="gz::sim::systems::LiftDrag">
      <a0>{A0}</a0>
      <alpha_stall>1.4</alpha_stall>
      <cla>{CLA}</cla>
      <cda>{CDA:.3f}</cda>
      <cma>0.0</cma>
      <cla_stall>-0.025</cla_stall>
      <cda_stall>0.0</cda_stall>
      <cma_stall>0.0</cma_stall>
      <area>{AREA:.6f}</area>
      <air_density>{RHO}</air_density>
      <cp>{f6(cp[0])} {f6(cp[1])} 0</cp>
      <forward>{f6(fw[0])} {f6(fw[1])} 0</forward>
      <upward>0 0 1</upward>
      <link_name>{NESTED}::rotor_{i}</link_name>
    </plugin>''')
    w('')
for i in range(4):
    w(f'''    <plugin filename="gz-sim-apply-joint-force-system"
      name="gz::sim::systems::ApplyJointForce">
      <joint_name>{NESTED}::rotor_{i}_joint</joint_name>
    </plugin>''')
w(f'''
    <plugin name="ArduPilotPlugin"
      filename="ArduPilotPlugin">
      <!-- Port settings -->
      <fdm_addr>127.0.0.1</fdm_addr>
      <fdm_port_in>9002</fdm_port_in>
      <connectionTimeoutMaxCount>5</connectionTimeoutMaxCount>
      <lock_step>1</lock_step>
      <have_32_channels>0</have_32_channels>

      <!-- Frame conventions
        Require by ArduPilot: change model and gazebo from XYZ to XY-Z coordinates
      -->
      <modelXYZToAirplaneXForwardZDown degrees="true">0 0 0 180 0 0</modelXYZToAirplaneXForwardZDown>
      <gazeboXYZToNED degrees="true">0 0 0 180 0 90</gazeboXYZToNED>

      <!-- Sensors -->
      <imuName>{NESTED}::imu_link::imu_sensor</imuName>

      <!--
          Channel N is SERVO(N+1), wired as on the real vehicle (SERVO1..4_FUNCTION 36, 33, 34, 35).
          MOT_PWM_MIN/MAX 1000/2000 -> [0, 1] -> target velocity [0, {MULTIPLIER}] rad/s (sign = spin direction).
          The multiplier is {OMEGA_MAX:.0f} rad/s plus the steady-state error of the P controller at full load,
          p_gain * 2 ms / Izz = {P_GAIN * 0.002 / ROTOR_IZZ:.2f} keeps the velocity loop stable, cmd_max is the motor torque limit (N.m).
        -->''')
for i, (arm, label, spin) in enumerate(ROTORS):
    w(f'''      <control channel="{i}">
        <jointName>{NESTED}::rotor_{i}_joint</jointName>
        <useForce>1</useForce>
        <multiplier>{spin * MULTIPLIER}</multiplier>
        <offset>0</offset>
        <servo_min>1000</servo_min>
        <servo_max>2000</servo_max>
        <type>VELOCITY</type>
        <p_gain>{P_GAIN}</p_gain>
        <i_gain>0</i_gain>
        <d_gain>0</d_gain>
        <i_max>0</i_max>
        <i_min>0</i_min>
        <cmd_max>{CMD_MAX}</cmd_max>
        <cmd_min>-{CMD_MAX}</cmd_min>
        <controlVelocitySlowdownSim>1</controlVelocitySlowdownSim>
      </control>
''')
w(f'''      <!-- Servo channel for payload drop (SERVO9, as on the Iris, so the stack's DO_SET_SERVO 9 2000 drops it) -->
      <!-- A COMMAND channel only relays the servo value to cmd_topic, but the plugin still requires an existing joint:
           use the payload's own joint, which (unlike CameraJoint) is present whatever cameras are enabled -->
      <control channel="8">
        <type>COMMAND</type>
        <jointName>{NESTED}::fog_joint</jointName>
        <cmd_topic>/supernova/gripper/cmd</cmd_topic>
        <multiplier>2000</multiplier>
        <servo_min>1000</servo_min>
        <servo_max>2000</servo_max>
        <offset>0</offset>
      </control>

    </plugin>

    <!-- Triggered publisher: converts servo command to drop signal -->
    <plugin filename="gz-sim-triggered-publisher-system"
      name="gz::sim::systems::TriggeredPublisher">
      <input type="gz.msgs.Double" topic="/supernova/gripper/cmd">
        <match field="data">2000</match>
      </input>
      <output type="gz.msgs.Empty" topic="/supernova/drop"/>
    </plugin>

    <!-- Triggered publisher: Smoke ON (using correct ParticleEmitter message types) -->
    <plugin filename="gz-sim-triggered-publisher-system"
      name="gz::sim::systems::TriggeredPublisher">
      <input type="gz.msgs.Double" topic="/supernova/gripper/cmd">
        <match field="data">2000</match>
      </input>
      <output type="gz.msgs.ParticleEmitter" topic="/model/supernova/model/{NESTED}/model/fog_emitter/link/fog_link/particle_emitter/emitter/cmd">
        emitting: {{data: true}}
      </output>
    </plugin>

  </model>
</sdf>
''')
open(OUT, 'w', newline='\n').write('\n'.join(o))
