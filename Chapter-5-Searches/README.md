# Chapter-5-Searches

This folder contains two notebooks to hunt for GW250114—one via a modelled approach and the other via a minimally modelled approach.

To run the notebooks, first create a conda environment with the required packages. You can do so by running 
`conda env create -f environment.yaml`

and you will also need to download the data, which you can do by running:

```
mkdir -p data && cd data/
curl -o GW250114_H1.hdf5 https://gwosc.org/archive/data/O4b_4KHZ_R1/1420820480/H-H1_GWOSC_O4b_4KHZ_R1-1420877824-4096.hdf5
curl -o GW250114_L1.hdf5 https://gwosc.org/archive/data/O4b_4KHZ_R1/1420820480/L-L1_GWOSC_O4b_4KHZ_R1-1420877824-4096.hdf5
```

Ensure that everything is in the same folder
