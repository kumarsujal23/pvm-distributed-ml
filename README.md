# Distributed Parallel ML using PVM
### Hyperparameter Search across a Heterogeneous Linux Cluster

![PVM](https://img.shields.io/badge/PVM-3.4.6-blue)
![Language](https://img.shields.io/badge/Language-C%20%7C%20Python-green)
![OS](https://img.shields.io/badge/OS-Linux%20Mint%20%7C%20Ubuntu-orange)
![Course](https://img.shields.io/badge/Course-Advanced%20OS%20Design-purple)

---

## Overview

This project implements a **distributed parallel hyperparameter search** for Logistic Regression using **PVM (Parallel Virtual Machine) 3.4.6** across two heterogeneous laptops connected on a local network.

- The **master** process runs on Linux Mint, spawns 6 slave tasks (3 local + 3 remote), sends each a unique hyperparameter combination, and collects accuracy results
- Each **slave** process receives its hyperparameters via PVM message passing, trains a Logistic Regression model using scikit-learn, and reports accuracy back
- Best result found: **C=0.1, max_iter=200, Accuracy=98.25%** on the breast cancer dataset

---

## Cluster Setup

| Machine | Owner | OS | IP | Role |
|---|---|---|---|---|
| Master | Kumar Sujal | Linux Mint | 10.145.39.81 | Master + 3 Slaves |
| Slave | Ishan | Ubuntu 22.04 | 10.145.12.84 | 3 Slaves |

---

## Repository Structure

```
pvm-distributed-ml/
├── README.md
├── src/
│   ├── master.c        # Master PVM process
│   ├── slave.c         # Slave PVM process
│   └── train.py        # Python ML training script
├── report/
│   └── pvm_sujal.pdf   # Full assignment report
└── images/
    ├── conf_output.png       # PVM conf showing 2 hosts
    ├── master_output.png     # Master program results
    ├── ps_a_output.png       # PVM ps -a task distribution
    └── ishan_slaves.png      # Slave processes on friend's machine
```

---

## Prerequisites

### On ALL machines (Linux Mint / Ubuntu)
```bash
sudo apt update
sudo apt install build-essential gcc g++ make wget openssh-server pvm pvm-dev libpvm3 -y
pip3 install scikit-learn numpy --break-system-packages
```

### On Arch Linux
```bash
sudo pacman -S base-devel openssh python python-pip --noconfirm
pip install scikit-learn numpy
sudo systemctl enable sshd && sudo systemctl start sshd
```

---

## Setup Instructions

### Step 1 — SSH Passwordless Authentication

On **your machine**:
```bash
ssh-keygen -t rsa -b 2048 -N "" -f ~/.ssh/id_rsa
ssh-copy-id friendusername@FRIEND_IP
```

On **friend's machine**:
```bash
ssh-keygen -t rsa -b 2048 -N "" -f ~/.ssh/id_rsa
ssh-copy-id yourusername@YOUR_IP
```

Test (should connect with no password):
```bash
ssh friendusername@FRIEND_IP
```

---

### Step 2 — Configure SSH and PVM

**SSH config** (`~/.ssh/config` on your machine):
```
Host FRIEND_IP
    User friendusername
```

**PVM hostfile** (`~/.pvmhosts` on your machine):
```
YOUR_HOSTNAME
FRIEND_IP lo=friendusername dx=/usr/lib/pvm3/lib/pvmd
```

**Environment variables** (add to `~/.bashrc` on both machines):
```bash
export PVM_ROOT=/usr/lib/pvm3
export PVM_RSH=/usr/bin/ssh
```

**Fix hostname resolution** (`/etc/hosts` on your machine):
```bash
sudo nano /etc/hosts
# Change: 127.0.1.1   YOUR_HOSTNAME
# To:     YOUR_REAL_IP   YOUR_HOSTNAME
```

---

### Step 3 — Clone and Build

```bash
git clone https://github.com/yourusername/pvm-distributed-ml.git
cd pvm-distributed-ml/src

# Compile master and slave
gcc -o master master.c -I/usr/include -L/usr/lib/x86_64-linux-gnu -lpvm3 -lgpvm3
gcc -o slave  slave.c  -I/usr/include -L/usr/lib/x86_64-linux-gnu -lpvm3 -lgpvm3
```

---

### Step 4 — Deploy Slave to Friend's Machine

```bash
# Find architecture name
pvmgetarch
# Output: LINUX64

# Create directory and copy slave binary
ssh friendusername@FRIEND_IP "mkdir -p ~/pvm3/bin/LINUX64"
scp src/slave    friendusername@FRIEND_IP:~/pvm3/bin/LINUX64/slave
scp src/train.py friendusername@FRIEND_IP:~/pvm_ml_project/

# Copy slave to your own PVM bin
sudo mkdir -p /usr/lib/pvm3/bin/LINUX64
sudo cp src/slave /usr/lib/pvm3/bin/LINUX64/slave

# Create project dir locally too
mkdir -p ~/pvm_ml_project
cp src/train.py ~/pvm_ml_project/
```

---

## Running the Program

### Start pvmd on friend's machine remotely
```bash
ssh FRIEND_IP "nohup pvmd > /tmp/pvmd_friend.log 2>&1 &"
```

### Start PVM on your machine
```bash
pvm ~/.pvmhosts
```

### Verify both hosts are connected
```
pvm> conf
```
Expected output:
```
2 hosts, 1 data format
                    HOST     DTID     ARCH   SPEED
  kumar-IdeaPad-3-15IAU7    40000  LINUX64    1000
            10.145.12.84    80000  LINUX64    1000
```

### Run the master program
```bash
pvm> quit
cd ~/pvm_ml_project
./master
```

### Expected output
```
Master TID: 262165
Sending 6 hyperparameter combinations to slaves...

Spawned 6 slave tasks

Sent to slave 0 -> C=0.0100, max_iter=100
Sent to slave 1 -> C=0.1000, max_iter=200
...

Waiting for results...

Result received -> C=0.1000  max_iter=200  accuracy=0.9825
Result received -> C=1.0000  max_iter=300  accuracy=0.9737
...

========== BEST HYPERPARAMETERS ==========
C=0.1000   max_iter=200   accuracy=0.9825
==========================================
```

### Verify task distribution (in another terminal while master runs)
```bash
pvm
pvm> ps -a
```
You should see 3 slaves on each machine:
```
                    HOST      TID   FLAG 0x COMMAND
  kumar-IdeaPad-3-15IAU7    40016     6/c,f slave
  kumar-IdeaPad-3-15IAU7    40017     6/c,f slave
  kumar-IdeaPad-3-15IAU7    40018     6/c,f slave
            10.145.12.84    8000d     6/c,f slave
            10.145.12.84    8000e     6/c,f slave
            10.145.12.84    8000f     6/c,f slave
```

### Shut down PVM
```bash
pvm
pvm> halt
```

---

## Hyperparameter Grid

| Slave # | C | max_iter | Accuracy |
|---|---|---|---|
| 0 | 0.01 | 100 | 96.49% |
| 1 | **0.1** | **200** | **98.25% ✅ Best** |
| 2 | 1.0 | 300 | 97.37% |
| 3 | 10.0 | 500 | 97.37% |
| 4 | 100.0 | 750 | 93.86% |
| 5 | 1000.0 | 1000 | 93.86% |

---

## Common Errors and Fixes

| Error | Cause | Fix |
|---|---|---|
| `Permission denied (publickey,password)` | PVM using wrong username | Add `lo=friendusername` in pvmhosts and `User` in ssh config |
| `netoutput() sendto: Invalid argument` | Hostname mapped to loopback in /etc/hosts | Change `127.0.1.1 HOSTNAME` to `REAL_IP HOSTNAME` in /etc/hosts |
| `scp: Is a directory` | Missing filename in scp destination | Add `/slave` at end of destination path |
| `PvmCantStart` | pvmd not running on remote machine | Run `ssh FRIEND_IP "nohup pvmd > /dev/null &"` |
| All slaves on master only | `PvmTaskDefault` lets PVM choose | Use `PvmTaskHost` to explicitly assign tasks per machine |

---

## Key PVM Console Commands

| Command | Description |
|---|---|
| `pvm ~/.pvmhosts` | Start PVM with hostfile |
| `pvm> conf` | Show all connected hosts |
| `pvm> ps -a` | Show all running tasks and their hosts |
| `pvm> add IP` | Dynamically add a host |
| `pvm> reset` | Kill all tasks, keep PVM running |
| `pvm> halt` | Shut down PVM completely |
| `pvm> quit` | Exit console, keep PVM running |

---

## How It Works

```
Master (Kumar's laptop)
    │
    ├── pvm_spawn() ──► Slave 0 (10.145.12.84) ──► train.py C=0.01  ──► accuracy
    ├── pvm_spawn() ──► Slave 1 (10.145.12.84) ──► train.py C=0.1   ──► accuracy
    ├── pvm_spawn() ──► Slave 2 (10.145.12.84) ──► train.py C=1.0   ──► accuracy
    ├── pvm_spawn() ──► Slave 3 (local)         ──► train.py C=10.0  ──► accuracy
    ├── pvm_spawn() ──► Slave 4 (local)         ──► train.py C=100.0 ──► accuracy
    └── pvm_spawn() ──► Slave 5 (local)         ──► train.py C=1000  ──► accuracy
    │
    └── Collects all results ──► Picks best accuracy ──► Prints winner
```

All 6 tasks run **simultaneously** in parallel across both machines.

---

## About PVM

PVM (Parallel Virtual Machine) was developed at Oak Ridge National Laboratory in 1989. It was groundbreaking as the first tool enabling heterogeneous machines to act as a single parallel computer. By the early 2000s it was replaced by MPI in production HPC environments. PVM 3.4.6 (2009) is its final release. Today it is used primarily as an educational tool to teach distributed computing fundamentals.

---

## Course Information

- **Course**: Advanced Operating System Design (EC60012)
- **Student**: Kumar Sujal (Roll: 23EC10096)
- **Partner**: Ishan
- **Date**: April 2026
