#!/bin/bash

# Exit immediately if a command exits with a non-zero status
set -e

# Set up the simulation
SCENARIO="${SCENARIO:-default}" # Scenario name (simulation/simulation_resources/scenarios/<name>.json) or path to a .json file: world, vehicles (with their cameras and poses), and custom objects
NUM_QUADS="${NUM_QUADS:-}" # Spawn only the first NUM_QUADS quads of the scenario (default = all)
NUM_VTOLS="${NUM_VTOLS:-}" # Spawn only the first NUM_VTOLS VTOLs of the scenario (default = all)
HEADLESS="${HEADLESS:-false}" # Options: true, false (default)

# NETWORK
SIM_SUBNET="${SIM_SUBNET:-10.42}" # Simulation subnet (default = 10.42) Note: this is overridden if INSTANCE != 0
AIR_SUBNET="${AIR_SUBNET:-10.22}" # Inter-vehicle subnet (default = 10.22) Note: this is overridden if INSTANCE != 0
SIM_ID="${SIM_ID:-100}" # Last byte of the simulation container IP (default = 100)
GROUND_ID="${GROUND_ID:-101}" # Last byte of the simulation container IP (default = 101)

# MODE
CENTRALIZED="${CENTRALIZED:-false}" # Options: true, false (default) - If true, all cameras will stream to the ground container. If false, each camera will stream to its own IP (useful for testing network conditions and scalability)
RCPILOT="${RCPILOT:-false}" # Options: true, false (default) - If true, the rcpilot repo will be cloned and built. This is useful for testing the rcpilot SDK and its integration with the AAS.
JETSON="${JETSON:-false}" # Options: true (default), false - If true, SITL and cameras are streamed to an external Jetson (on the same LAN as this PC) instead of aircraft containers
JETSON_IPS="${JETSON_IPS:-192.168.55.1}" # Comma-separated Jetson IPs, one per drone in drone ID order, used when JETSON=true (default = 192.168.55.1)
GND_CONTAINER="${GND_CONTAINER:-true}" # Options: true (default), false

# EVAAT
EVAAT="${EVAAT:-false}" # Options: true, false (default) - If true, mount evaat_embedded_py and run its drone stack in each aircraft container and its GCS in the ground container
EVAAT_DIR="${EVAAT_DIR:-}" # evaat_embedded_py checkout on the host, used when EVAAT=true (default = github_clones/evaat_embedded_py)
EVAAT_DRONE_CONFIG="${EVAAT_DRONE_CONFIG:-}" # evaat drone config, relative to EVAAT_DIR; {id} is replaced by the drone ID (default = config/sitl/drone{id}.yml)
[[ -n "$EVAAT_DRONE_CONFIG" ]] || EVAAT_DRONE_CONFIG='config/sitl/drone{id}.yml' # Set apart: the braces would end a ${...:-default}
EVAAT_GCS_CONFIG="${EVAAT_GCS_CONFIG:-config/sitl/gcs.yml}" # evaat GCS config, relative to EVAAT_DIR (default = config/sitl/gcs.yml, ESEFEX)

# DISPLAY
RTF="${RTF:-1.0}" # Target real-time factor (default = 1.0), set to <=0.0 for as fast as possible execution
START_AS_PAUSED="${START_AS_PAUSED:-false}" # Options: true, false (default)
INSTANCE="${INSTANCE:-0}" # Integer ID to make docker network/container names unique as well as offsetting the second byte of the subnets (default = 0)

# Set unique subnets and container/network names based on INSTANCE
SIM_BYTE_1=$(echo "$SIM_SUBNET" | cut -d'.' -f1)
SIM_BYTE_2=$(echo "$SIM_SUBNET" | cut -d'.' -f2)
SIM_SUBNET="${SIM_BYTE_1}.$((SIM_BYTE_2 + INSTANCE))"
AIR_BYTE_1=$(echo "$AIR_SUBNET" | cut -d'.' -f1)
AIR_BYTE_2=$(echo "$AIR_SUBNET" | cut -d'.' -f2)
AIR_SUBNET="${AIR_BYTE_1}.$((AIR_BYTE_2 + INSTANCE))"
SIM_NET_NAME="aas-sim-network-inst${INSTANCE}"
AIR_NET_NAME="aas-air-network-inst${INSTANCE}"
SIM_CONT_NAME="simulation-container-inst${INSTANCE}"
GND_CONT_NAME="ground-container-inst${INSTANCE}"

PARENT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
RESOURCES_DIR="${PARENT_DIR}/simulation/simulation_resources"

# Validate and resolve the scenario: sets SCENARIO_FILE, WORLD, NUM_QUADS, NUM_VTOLS, NUM_DRONES, ANY_VIO_BRIDGE,
# and the per-drone arrays DRONE_TYPES, DRONE_MODELS, DRONE_CAMERA_PITCHES, DRONE_VIO_BRIDGES (in drone ID order)
SCENARIO_SHELL=$(python3 "${RESOURCES_DIR}/scripts/scenario.py" "$SCENARIO" --num-quads "$NUM_QUADS" --num-vtols "$NUM_VTOLS" \
  --rcpilot "$RCPILOT" --jetson "$JETSON" --format shell) || exit 1
eval "$SCENARIO_SHELL"
echo "Scenario: $SCENARIO_FILE (world: $WORLD, quads: $NUM_QUADS, VTOLs: $NUM_VTOLS)"
echo "Target RTF: $RTF"

# Mount the scenarios folder into the simulation container, so scenarios can be edited from the host (changes apply on the next run).
# A scenario file outside that folder is mounted on its own at /aas/scenario.json
CONTAINER_SCENARIOS_DIR=/aas/simulation_resources/scenarios
SCENARIO_OPTS="--volume ${RESOURCES_DIR}/scenarios:${CONTAINER_SCENARIOS_DIR}"
if [[ "$(realpath "$(dirname "$SCENARIO_FILE")")" == "$(realpath "${RESOURCES_DIR}/scenarios")" ]]; then
  CONTAINER_SCENARIO_FILE="${CONTAINER_SCENARIOS_DIR}/$(basename "$SCENARIO_FILE")"
else
  CONTAINER_SCENARIO_FILE=/aas/scenario.json
  SCENARIO_OPTS+=" --volume ${SCENARIO_FILE}:${CONTAINER_SCENARIO_FILE}:ro"
fi
SCENARIO_OPTS+=" --env SCENARIO_FILE=${CONTAINER_SCENARIO_FILE}"
# Use the selected world from the host, including newly added worlds, without rebuilding the simulation image.
SCENARIO_OPTS+=" --volume ${RESOURCES_DIR}/worlds/${WORLD}.sdf:/aas/simulation_resources/worlds/${WORLD}.sdf:ro"

if [[ "$JETSON" == "true" && "$CENTRALIZED" == "true" ]]; then
  echo "JETSON=true and CENTRALIZED=true are mutually exclusive (streams go either to the Jetson or to the ground container)" >&2
  exit 1
fi
if [[ "$JETSON" == "true" ]]; then
  IFS=',' read -ra JETSON_IP_LIST <<< "$JETSON_IPS"
  if [[ ${#JETSON_IP_LIST[@]} -ne $NUM_DRONES ]]; then
    echo "JETSON_IPS must list one IP per drone: got ${#JETSON_IP_LIST[@]} IP(s) for $NUM_DRONES drone(s)" >&2
    exit 1
  fi
fi

# EVAAT: the evaat_embedded_py checkout is mounted at /aas/evaat in the ground and aircraft containers (not in the images)
EVAAT_GND_OPTS=""
EVAAT_AIR_OPTS=()
if [[ "$EVAAT" == "true" ]]; then
  for flag in "RCPILOT=$RCPILOT" "CENTRALIZED=$CENTRALIZED"; do
    if [[ "${flag#*=}" == "true" ]]; then
      echo "EVAAT=true does not support ${flag}" >&2
      exit 1
    fi
  done
  if [[ "$GND_CONTAINER" != "true" ]]; then
    echo "EVAAT=true requires GND_CONTAINER=true (the evaat GCS runs in the ground container)" >&2
    exit 1
  fi
  EVAAT_DIR="${EVAAT_DIR:-${PARENT_DIR}/github_clones/evaat_embedded_py}"
  if [[ ! -x "${EVAAT_DIR}/evaatctl" ]]; then
    echo "EVAAT_DIR=${EVAAT_DIR} is not an evaat_embedded_py checkout (no evaatctl)" >&2
    exit 1
  fi
  EVAAT_DIR=$(realpath "$EVAAT_DIR")
  # With JETSON=true, the evaat drone stack runs on the Jetsons (no aircraft containers): only the GCS config is used here
  EVAAT_CONFIGS=("$EVAAT_GCS_CONFIG")
  if [[ "$JETSON" != "true" ]]; then
    for id in $(seq 1 $NUM_DRONES); do EVAAT_CONFIGS+=("${EVAAT_DRONE_CONFIG//\{id\}/$id}"); done
  fi
  for config in "${EVAAT_CONFIGS[@]}"; do
    if [[ ! -f "${EVAAT_DIR}/${config}" ]]; then
      echo "evaat config ${EVAAT_DIR}/${config} not found (see EVAAT_DRONE_CONFIG and EVAAT_GCS_CONFIG)" >&2
      exit 1
    fi
  done
  if [[ "$JETSON" == "true" ]]; then
    echo "EVAAT: ${EVAAT_DIR} (GCS: ${EVAAT_GCS_CONFIG}, drones: on the Jetsons)"
  else
    echo "EVAAT: ${EVAAT_DIR} (GCS: ${EVAAT_GCS_CONFIG}, drones: ${EVAAT_DRONE_CONFIG})"
  fi
  # QTWEBENGINE_DISABLE_SANDBOX: QtWebEngine (the GCS map) refuses to run as root, as in the container, with its sandbox
  EVAAT_GND_OPTS="--volume ${EVAAT_DIR}:/aas/evaat --env EVAAT=true --env EVAAT_CONFIG=${EVAAT_GCS_CONFIG} --env QTWEBENGINE_DISABLE_SANDBOX=1"
  for id in $(seq 1 $NUM_DRONES); do
    EVAAT_AIR_OPTS[$id]="--volume ${EVAAT_DIR}:/aas/evaat --env EVAAT=true --env EVAAT_CONFIG=${EVAAT_DRONE_CONFIG//\{id\}/$id}"
  done
fi

# The ground container runs on the host network with EVAAT=true and JETSON=true: the evaat GCS links to the drones on the
# Jetsons by UDP broadcast, which can't cross a docker network. SITL then sends the ground's MAVLink to 127.0.0.1
GND_HOST_NETWORK=false
if [[ "$EVAAT" == "true" && "$JETSON" == "true" ]]; then
  GND_HOST_NETWORK=true
  GND_NET_OPTS="--net=host"
else
  GND_NET_OPTS="--net=$SIM_NET_NAME --ip=${SIM_SUBNET}.90.${GROUND_ID}"
fi

# Detect the environment (Ubuntu/GNOME, WSL, etc.)
if command -v gnome-terminal >/dev/null 2>&1 && [ -n "$XDG_CURRENT_DESKTOP" ]; then
  DESK_ENV="gnome"
elif grep -qEi "(Microsoft|WSL)" /proc/version &> /dev/null; then
  DESK_ENV="wsl"
else
  echo "Unsupported environment" 
  exit 1
fi
echo "Desktop environment: $DESK_ENV"
# Terminal emulator used to launch the containers
if [[ "$DESK_ENV" == "gnome" ]]; then
  TERMINAL="${TERMINAL:-gnome}" # Options: gnome (default on GNOME), xterm
else
  TERMINAL="${TERMINAL:-xterm}" # Options: xterm (default on WSL), gnome
fi
echo "Terminal: $TERMINAL"

# Create docker networks
docker network inspect $SIM_NET_NAME >/dev/null 2>&1 || docker network create --subnet=${SIM_SUBNET}.0.0/16 $SIM_NET_NAME
docker network inspect $AIR_NET_NAME >/dev/null 2>&1 || docker network create --subnet=${AIR_SUBNET}.0.0/16 $AIR_NET_NAME

# Grant access to the X server
if command -v xhost >/dev/null 2>&1; then 
  xhost +local:docker
fi

# WSL-specific options
WSL_OPTS="--env WAYLAND_DISPLAY=$WAYLAND_DISPLAY --env PULSE_SERVER=$PULSE_SERVER --volume /usr/lib/wsl:/usr/lib/wsl \
--env MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA --env LD_LIBRARY_PATH=/usr/lib/wsl/lib --env LIBGL_ALWAYS_SOFTWARE=0 --env __GLX_VENDOR_LIBRARY_NAME=nvidia"

# Get display dimensions
resolution=$(xrandr 2>/dev/null | grep " connected primary" | grep -oE '[0-9]+x[0-9]+' | head -1)
if [[ ! "$resolution" =~ ^[0-9]+x[0-9]+$ ]]; then
  resolution=$(xrandr 2>/dev/null | grep " connected" | grep -oE '[0-9]+x[0-9]+' | head -1) # Fallback
fi
if [[ "$resolution" =~ ^[0-9]+x[0-9]+$ ]]; then
  SCREEN_WIDTH=$(echo "$resolution" | cut -d'x' -f1)
  SCREEN_HEIGHT=$(echo "$resolution" | cut -d'x' -f2)
  echo "Detected display: ${SCREEN_WIDTH}x${SCREEN_HEIGHT}"
else
  SCREEN_WIDTH=1920
  SCREEN_HEIGHT=1080
  echo "Fallback resolution to ${SCREEN_WIDTH}x${SCREEN_HEIGHT} default"
fi

# Function to calculate terminal position based on ID
calculate_terminal_position() {
  local term_id=$1
  SCREEN_SCALE=$((SCREEN_HEIGHT * 100 / 1080)) # Full HD = 100%
  X_POS=$(( (50 + term_id * 50) * SCREEN_SCALE / 100 ))
  Y_POS=$(( (term_id * 125) * SCREEN_SCALE / 100 ))
}

# Setup terminal dimensions and enable Shift+Ctrl+c, Shift+Ctrl+v copy-paste in Xterm (built into GNOME Terminal)
TERM_COLS=160
TERM_ROWS=32
FONT_SIZE=10 # Xterm only
TERM_ZOOM=0.9 # GNOME Terminal only (uses the default profile)
XTERM_CONFIG_ARGS=(
  -xrm 'XTerm*selectToClipboard: true'
  -xrm 'XTerm*VT100.Translations: #override \
    Ctrl Shift <Key>C: copy-selection(CLIPBOARD) \n\
    Ctrl Shift <Key>V: insert-selection(CLIPBOARD)'
)

# Function to run a command in a new terminal window: launch_terminal <title> <position_id> <command>
launch_terminal() {
  local title=$1
  local term_id=$2
  local cmd=$3
  calculate_terminal_position $term_id
  if [[ "$TERMINAL" == "gnome" ]]; then
    # --wait keeps the client alive until the command exits, the final read emulates xterm's -hold
    # Note: window positioning is ignored on Wayland, only the size is applied
    gnome-terminal --wait --title="$title" --zoom=$TERM_ZOOM \
      --geometry="${TERM_COLS}x${TERM_ROWS}+${X_POS}+${Y_POS}" \
      -- bash -c "$cmd; echo; read -n 1 -s -p 'Process exited, press any key to close...'" &
  else
    xterm "${XTERM_CONFIG_ARGS[@]}" -title "$title" -fa Monospace -fs $FONT_SIZE -bg black -fg white \
      -geometry "${TERM_COLS}x${TERM_ROWS}+${X_POS}+${Y_POS}" -hold -e bash -c "$cmd" &
  fi
}

VIO_SIM_OPTS=""
VIO_AIR_OPTS=""
if [[ "$ANY_VIO_BRIDGE" == "true" ]]; then
  # Use identical source geometry for Gazebo and calibration, even with older images: the D435 and each VIO vehicle model
  VIO_SIM_OPTS="--volume ${PARENT_DIR}/simulation/simulation_resources/aircraft/sensors/d435:/aas/simulation_resources/aircraft/sensors/d435:ro"
  for model in $(for i in "${!DRONE_MODELS[@]}"; do [[ "${DRONE_VIO_BRIDGES[$i]}" == "true" ]] && echo "${DRONE_MODELS[$i]}"; done | sort -u); do
    VIO_SIM_OPTS+=" --volume ${PARENT_DIR}/simulation/simulation_resources/aircraft/vehicles/${model}:/aas/simulation_resources/aircraft/vehicles/${model}:ro"
  done
  VIO_AIR_OPTS="--volume ${PARENT_DIR}/simulation/simulation_resources/aircraft:/aas/vio_models:ro"
fi

# Launch the simulation container
DOCKER_CMD="docker run -it --rm \
  --volume /tmp/.X11-unix:/tmp/.X11-unix:rw --device /dev/dri --gpus all \
  --volume ${PARENT_DIR}/simulation/simulation.yml.erb:/aas/simulation.yml.erb:ro \
  --volume ${RESOURCES_DIR}/scripts:/aas/simulation_resources/scripts:ro \
  ${SCENARIO_OPTS} \
  --volume ${RESOURCES_DIR}/objects:/aas/simulation_resources/objects:ro \
  --volume ${RESOURCES_DIR}/world_models:/aas/simulation_resources/world_models:ro \
  --env DISPLAY=$DISPLAY --env QT_X11_NO_MITSHM=1 --env NVIDIA_DRIVER_CAPABILITIES=all --env XDG_RUNTIME_DIR=$XDG_RUNTIME_DIR --env GST_DEBUG=3 \
  --env HEADLESS=$HEADLESS --env NUM_QUADS=$NUM_QUADS --env NUM_VTOLS=$NUM_VTOLS --env WORLD=$WORLD $VIO_SIM_OPTS \
  --env SIMULATED_TIME=true --env RTF=$RTF --env START_AS_PAUSED=$START_AS_PAUSED \
  --env JETSON=$JETSON --env JETSON_IPS=$JETSON_IPS --env GND_HOST_NETWORK=$GND_HOST_NETWORK \
  --env SIM_SUBNET=$SIM_SUBNET --env GROUND_ID=$GROUND_ID \
  --env GND_CONTAINER=$GND_CONTAINER --env CENTRALIZED=$CENTRALIZED \
  --env ROS_DOMAIN_ID=$SIM_ID \
  --privileged \
  --name $SIM_CONT_NAME"
# With JETSON=true, use host networking so the simulation can reach the Jetson on the LAN (and vice versa)
if [[ "$JETSON" == "true" ]]; then
  DOCKER_CMD="$DOCKER_CMD --net=host"
else
  DOCKER_CMD="$DOCKER_CMD --net=$SIM_NET_NAME --ip=${SIM_SUBNET}.90.${SIM_ID}"
fi
# Add WSL-specific options and complete the command
if [[ "$DESK_ENV" == "wsl" ]]; then
  DOCKER_CMD="$DOCKER_CMD $WSL_OPTS"
else
  # Exposing the NVIDIA GPU to Docker does not select it for X11 rendering on hybrid-GPU laptops.
  DOCKER_CMD="$DOCKER_CMD --env __NV_PRIME_RENDER_OFFLOAD=1 --env __GLX_VENDOR_LIBRARY_NAME=nvidia"
fi
DOCKER_CMD="$DOCKER_CMD simulation-image"
launch_terminal "Simulation" 0 "$DOCKER_CMD"

if [[ "$GND_CONTAINER" == "true" ]]; then
  sleep 1.0 # Limit resource usage
  # Launch the ground container
  DOCKER_CMD="docker run -it --rm \
    --ipc=host \
    --volume ${PARENT_DIR}/github_clones/Projeto-Enxame-Drones:/aas/Projeto-Enxame-Drones \
    --volume /tmp/.X11-unix:/tmp/.X11-unix:rw --device /dev/dri --gpus all \
    --volume ${PARENT_DIR}/github_clones/rcpilot/src:/workspaces/rcpilot/src:cached \
    --volume ${PARENT_DIR}/github_clones/rcpilot/log:/workspaces/rcpilot/log:cached \
    --volume ${PARENT_DIR}/github_clones/rcpilot/sdk:/workspaces/rcpilot/sdk:cached \
    --env DISPLAY=$DISPLAY --env QT_X11_NO_MITSHM=1 --env NVIDIA_DRIVER_CAPABILITIES=all --env XDG_RUNTIME_DIR=$XDG_RUNTIME_DIR --env GST_DEBUG=3 \
    --env HEADLESS=$HEADLESS --env RCPILOT=$RCPILOT \
    ${EVAAT_GND_OPTS} \
    --env NUM_QUADS=$NUM_QUADS --env NUM_VTOLS=$NUM_VTOLS \
    --env SIMULATED_TIME=true --env CENTRALIZED=$CENTRALIZED \
    --env ROS_DOMAIN_ID=$GROUND_ID \
    ${GND_NET_OPTS} \
    --privileged \
    --name $GND_CONT_NAME"
  # Add WSL-specific options and complete the command
  if [[ "$DESK_ENV" == "wsl" ]]; then
    DOCKER_CMD="$DOCKER_CMD $WSL_OPTS"
  fi
  if [[ "$RCPILOT" == "true" ]]; then
    DOCKER_CMD="$DOCKER_CMD rc-ground-image"
  else
    DOCKER_CMD="$DOCKER_CMD ground-image"
  fi
  launch_terminal "Ground" 1 "$DOCKER_CMD"
fi

# Function to launch one aircraft container per drone, with the drone's type, model, camera pitch, and VIO bridge from the scenario
launch_aircraft_containers() {
  for i in $(seq 0 $((NUM_DRONES - 1))); do
    local DRONE_ID=$((i + 1))
    local drone_type=${DRONE_TYPES[$i]}
    sleep 1.0 # Limit resource usage
    local NAME_AIRCRAFT_CNT="aircraft-container-inst${INSTANCE}_${DRONE_ID}"
    DOCKER_CMD="docker run -it --rm \
      --ipc=host \
      --volume ${PARENT_DIR}/aircraft/aircraft.yml.erb:/aas/aircraft.yml.erb:ro \
      --volume ${PARENT_DIR}/github_clones/Projeto-Enxame-Drones:/aas/Projeto-Enxame-Drones \
      --volume ${PARENT_DIR}/github_clones/rcpilot/src:/workspaces/rcpilot/src:cached \
      --volume ${PARENT_DIR}/github_clones/rcpilot/sdk:/workspaces/rcpilot/sdk:cached \
      --volume ${PARENT_DIR}/github_clones/rcpilot/log:/workspaces/rcpilot/log:cached \
      --volume /tmp/.X11-unix:/tmp/.X11-unix:rw --device /dev/dri --gpus all \
      --env DISPLAY=$DISPLAY --env QT_X11_NO_MITSHM=1 --env NVIDIA_DRIVER_CAPABILITIES=all --env XDG_RUNTIME_DIR=$XDG_RUNTIME_DIR --env GST_DEBUG=3 \
      --env HEADLESS=$HEADLESS \
      --env DRONE_TYPE=$drone_type --env VEHICLE_MODEL=${DRONE_MODELS[$i]} --env DRONE_ID=$DRONE_ID \
      ${EVAAT_AIR_OPTS[$DRONE_ID]} \
      --env VIO_BRIDGE=${DRONE_VIO_BRIDGES[$i]} --env CAMERA_PITCH=${DRONE_CAMERA_PITCHES[$i]} $VIO_AIR_OPTS \
      --env SIMULATED_TIME=true --env CENTRALIZED=$CENTRALIZED \
      --env JETSON=$JETSON \
      --env SIM_SUBNET=$SIM_SUBNET --env AIR_SUBNET=$AIR_SUBNET --env SIM_ID=$SIM_ID --env GROUND_ID=$GROUND_ID \
      --env GND_CONTAINER=$GND_CONTAINER --env RCPILOT=$RCPILOT \
      --env ROS_DOMAIN_ID=$DRONE_ID \
      --net=$SIM_NET_NAME --ip=${SIM_SUBNET}.90.$DRONE_ID \
      --privileged \
      --name $NAME_AIRCRAFT_CNT"
    # Add WSL-specific options and complete the command
    if [[ "$DESK_ENV" == "wsl" ]]; then
      DOCKER_CMD="$DOCKER_CMD $WSL_OPTS"
    fi
    if [[ "$RCPILOT" == "true" ]]; then
      DOCKER_CMD="$DOCKER_CMD rc-aircraft-image"
    else
      DOCKER_CMD="$DOCKER_CMD aircraft-image"
    fi
    launch_terminal "${drone_type^^} $DRONE_ID" $(($DRONE_ID + 1)) "$DOCKER_CMD"
  done
}
# With JETSON=true, the aircraft software runs on the Jetson instead of in aircraft containers
if [[ "$JETSON" == "false" ]]; then
  launch_aircraft_containers
fi  

if [[ "$GND_CONTAINER" == "true" ]]; then
  sleep 2.0 # Once all containers are up, connect ground and aircraft containers to the air network
  if [[ "$GND_HOST_NETWORK" == "false" ]]; then
    docker network connect --ip=${AIR_SUBNET}.90.$GROUND_ID $AIR_NET_NAME $GND_CONT_NAME
  fi
  if [[ "$JETSON" == "false" ]]; then
    for i in $(seq 1 $NUM_DRONES); do
      docker network connect --ip=${AIR_SUBNET}.90.$i $AIR_NET_NAME "aircraft-container-inst${INSTANCE}_${i}"
    done
  fi
fi

echo "Fly, my pretties, fly!"
echo "Press any key to stop all containers and close the terminals..."
read -n 1 -s # Wait for user input

# Cleanup function
cleanup() {
  DOCKER_PIDS=$(pgrep -f "docker run.*inst${INSTANCE}" 2>/dev/null || true)
  # Record the bash wrappers before stopping the containers (GNOME Terminal windows close when their wrapper exits)
  WRAPPER_PIDS=""
  for dpid in $DOCKER_PIDS; do
    wpid=$(ps -o ppid= -p $dpid 2>/dev/null | tr -d ' ')
    if [[ -n "$wpid" && "$(ps -o comm= -p $wpid 2>/dev/null)" == "bash" ]]; then # Never kill gnome-terminal-server itself
      WRAPPER_PIDS+="$wpid "
    fi
  done
  CONTAINER_NAMES=("${SIM_CONT_NAME}" "${GND_CONT_NAME}" "aircraft-container-inst${INSTANCE}")
  CONTAINERS_TO_STOP=""
  for name in "${CONTAINER_NAMES[@]}"; do
      CONTAINERS_TO_STOP+=$(docker ps -a -q --filter name="${name}" 2>/dev/null || true)
      CONTAINERS_TO_STOP+=" "
  done
  echo "Stopping Docker containers (this will take a few seconds)..."
  if [ -n "$CONTAINERS_TO_STOP" ]; then
      echo "$CONTAINERS_TO_STOP" | xargs docker stop
  fi
  docker network rm $SIM_NET_NAME 2>/dev/null && echo "Removed $SIM_NET_NAME" || echo "Network $SIM_NET_NAME not found or already removed"
  docker network rm $AIR_NET_NAME 2>/dev/null && echo "Removed $AIR_NET_NAME" || echo "Network $AIR_NET_NAME not found or already removed"
  if [ -n "$DOCKER_PIDS" ]; then
    for dpid in $DOCKER_PIDS; do
      PARENT_PID=$(ps -o ppid= -p $dpid 2>/dev/null | tr -d ' ') # Determine process pids with a parent pid
      if [ -n "$PARENT_PID" ]; then
        echo "Killing terminal process $dpid"
        kill $dpid 2>/dev/null || true
      fi
    done
  fi
  if [[ "$TERMINAL" == "gnome" ]]; then
    for wpid in $WRAPPER_PIDS; do
      kill $wpid 2>/dev/null && echo "Closing terminal window $wpid" || true
    done
  fi
  echo "All-clear"
}
# Set trap to cleanup on script interruption (Ctrl+C, etc.)
trap cleanup EXIT INT TERM
