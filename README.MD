## TLS Classifier Model
A project which trains a model which attempts tp classifies TLS traffic.
Built to be trained on a Intel A770 16GB. Does not use CUDA.
Buildexec.sh builds a CPU-only portable executable which can be used on any system.

## Use
    WINDOWS STANDALONE
    .\classify capture.pcap
    .\classify capture.pcap --no-tls-filter
    LINUX STANDALONE
    ./classify capture.pcap
    ./classify capture.pcap --no-tls-filter
    SCRIPT
    python classify capture.pcap
    python classify.py capture.pcap --no-tls-filter

## Credits
Uses the Cesnet-Datazoo package [[https://github.com/CESNET/cesnet-datazoo]]