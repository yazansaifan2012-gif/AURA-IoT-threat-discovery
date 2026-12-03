# Dataset files used for the reported runs

File names and sizes as read from the experiment machine (`data\` of the project root).
Row counts are those printed by `src/data_preprocessing.py` at load time (no row is removed).

| Paper name | Folder | File | Size (bytes) | Rows loaded | Benign rows |
|---|---|---|---|---|---|
| TON-IoT | data/TON-IoT | TON_IoT.csv (= Train_Test_Network.csv of the TON_IoT network subset) | 29,902,775 | 211,043 | 50,000 |
| Edge-IIoT | data/Edge-IIoT | ML-EdgeIIoT-dataset.csv (machine-learning subset of Edge-IIoTset) | 82,184,390 | 157,800 | 24,301 |
| CICIoT2023 | data/CICIOT2023 | ciciot2023.csv (one merged CSV of 79,935 flows from the CIC-IoT-2023 CSV release; distributed with this code) | 23,534,013 | 79,935 | 1,859 |
| CICIDS2017 (random split) | data/CICI20 | cicids2017_cleaned.csv (merged, de-duplicated MachineLearningCVE flow features; raw release 2,830,743 rows) | 717,247,573 | 2,520,751 | 2,095,057 |
| CICIDS2017 (day-ordered) | data/CICIDS2017_days | the eight official per-day MachineLearningCVE files, assigned to days by file name | see below | | |

Per-day files (temporal protocol), the eight official `MachineLearningCVE` CSVs of CICIDS2017:

| File | Size (bytes) |
|---|---|
| Monday-WorkingHours.pcap_ISCX.csv | 176,927,918 |
| Tuesday-WorkingHours.pcap_ISCX.csv | 135,078,995 |
| Wednesday-workingHours.pcap_ISCX.csv | 225,166,395 |
| Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv | 52,023,263 |
| Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv | 83,102,436 |
| Friday-WorkingHours-Morning.pcap_ISCX.csv | 58,316,725 |
| Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv | 76,906,168 |
| Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv | 77,123,859 |
