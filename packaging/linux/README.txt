georeg for one Linux machine. Nothing here uses the internet.

  sudo ./install.sh --folder images=/srv/images     install for the whole machine
  ./install.sh --folder images=$HOME/images         or for yourself alone, no root needed
  ./check.sh                                        only test this machine, change nothing
  sudo /opt/georeg/uninstall.sh                     remove georeg, keep its data
  sudo /opt/georeg/uninstall.sh --purge             remove its data too

It needs a 64-bit Intel or AMD machine with systemd and glibc 2.28 or later (Red Hat or
Rocky 8, Ubuntu 20.04, Debian 10, or newer), and 8 GB of memory at least; 48 to 64 GB is
recommended. check.sh says how much disk it takes and what is missing.

An NVIDIA GPU is used when its driver (580 or later) is installed. CUDA comes with georeg.

georeg then answers at http://127.0.0.1:8420/ on that machine only, with no sign-in. From
another computer: ssh -L 8420:127.0.0.1:8420 NAME@MACHINE, then the same address.

To upgrade, unpack the newer package and run its install.sh. To add a folder or change the
port, run install.sh again with --folder or --port. Your database and settings are kept.

Before running it: sha256sum -c georeg-...-linux-x86_64.tar.sha256 checks the copy.
