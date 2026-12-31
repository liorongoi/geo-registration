georeg for one Linux machine. Nothing here uses the internet.

  sudo ./install.sh --folder images=/srv/images     install for the whole machine
  ./install.sh --folder images=$HOME/images         or for yourself alone, no root needed
  ./check.sh                                        only test this machine, change nothing
  sudo /opt/georeg/uninstall.sh                     remove georeg, keep its data
  sudo /opt/georeg/uninstall.sh --purge             remove its data too

It needs a 64-bit Intel or AMD machine with systemd and glibc 2.28 or later (Red Hat or
Rocky 8, Ubuntu 20.04, Debian 10, or newer), and 8 GB of memory at least; 48 to 64 GB is
recommended. check.sh says how much disk it takes and what is missing.

An NVIDIA GPU is used, and needs NVIDIA's driver, 580 or later. CUDA comes with georeg. On
a machine with an NVIDIA GPU georeg never falls back to the processor alone: without a
working driver it does not install, and does not start.

install.sh asks whether people should open georeg from their own computers, and which port
its page gets, from a list of free ones. Nothing else needs installing: no containers, no
web server, no database. With --yes it asks nothing (--help lists the options).

Yes, for several people: georeg answers at https://MACHINE:8420/ (or the port you chose),
and everyone signs in. install.sh asks for a password for the administrator, georeg-admin,
and prints the addresses. Sign in as georeg-admin and add the others with the Users button.
The browser warns the first time, because georeg made its certificate itself: compare the
fingerprint install.sh printed. With your organisation's own certificate there is no
warning: sudo ./install.sh --shared --cert FILE --cert-key FILE

No, for this machine only: georeg answers at http://127.0.0.1:8420/ with no sign-in. From
another computer: ssh -L 8420:127.0.0.1:8420 NAME@MACHINE, then the same address.

To upgrade, unpack the newer package and run its install.sh. To add a folder, change the
port or let others in, run install.sh again. Your database, settings and users are kept.

Before running it: sha256sum -c georeg-...-linux-x86_64.tar.sha256 checks the copy.
