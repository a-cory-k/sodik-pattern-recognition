#!/bin/bash

# 1. Ask for the remote username
read -p "Enter your CIIRC username: " REMOTE_USER

# 2. Define the remote path
REMOTE_HOST="data.ciirc.cvut.cz"
REMOTE_PATH="/nfs/projects/VideoPI/"

# 3. Detect Platform and set Local Mount Point
OS_TYPE=$(uname -s)

if [ "$OS_TYPE" == "Darwin" ]; then
    # macOS: Mounting in Home dir to avoid System Integrity issues
    LOCAL_MOUNT="$HOME/mnt/sodik"
    # FUSE-T/macFUSE specific options for stability on Mac
    SSHFS_OPTS="-o reconnect,compression=yes,volname=SODIK_Remote"
else
    # Linux: Using the standard /mnt (requires sudo for dir creation)
    LOCAL_MOUNT="/mnt/sodik"
    SSHFS_OPTS="-o reconnect,compression=yes"
fi

echo "Detected OS: $OS_TYPE"
echo "Targeting: $LOCAL_MOUNT"

# 4. Create local mount point if it doesn't exist
if [ ! -d "$LOCAL_MOUNT" ]; then
    echo "Creating local directory $LOCAL_MOUNT..."
    if [ "$OS_TYPE" == "Darwin" ]; then
        mkdir -p "$LOCAL_MOUNT"
    else
        sudo mkdir -p "$LOCAL_MOUNT"
        sudo chown $USER:$USER "$LOCAL_MOUNT"
    fi
fi

# 5. Check if already mounted
if mount | grep -q "$LOCAL_MOUNT"; then
    echo "Already mounted at $LOCAL_MOUNT."
else
    echo "Connecting to $REMOTE_HOST..."
    sshfs ${REMOTE_USER}@${REMOTE_HOST}:${REMOTE_PATH} "$LOCAL_MOUNT" $SSHFS_OPTS
    
    if [ $? -eq 0 ]; then
        echo "Successfully mounted!"
    else
        echo "Mount failed. Check your credentials or SSH connection."
    fi
fi