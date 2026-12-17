PE42820_Readme.txt

SnP Filename convention:

S_PExxxxx_Temperature_VDD_VIH_VIL_ONpath_Serial#_Insertion

Example file:


S_pe42821_20130719_25C_3.400V_3.100V_0.000V_RF1_S2P_SN3_A

All files are deembedded.


PExxxxx = Product number
Temperature = Temperature of DUT when measured
VDD = VDD of test iteration
VIH = Logic High Control Voltage Level
VIL = Logic Low Control Voltage Level
ONpath = Path that is connected to the RF common / ANT port to create a through path
Serial# = serial number of part tested
Insertion = Is rarely used and will show as A. this will change if multiple
            insertions are required to collect all S-parameters of a device with
            more than 12 RF ports.
____________________________________
VNA port defintions:
Port 1 = RFC
Port 2 = RF1
Port 3 = RF2
____________________________________
PCB Part Number = 101-0778-01
PCB Date Code = 1303
____________________________________
De-embedding Date = 07/15/2013
Engineer = DA