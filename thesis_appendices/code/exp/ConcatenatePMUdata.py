import os
import pandas as pd
data_dir = os.environ.get("EPFL_RAW_HOURLY_DIR", "/home/alvin/nanotera-stg2.epfl.ch/data/2019/Mar/15/")
data_columns = ['Latency [s]', 'Frequency [Hz]', 'ROCOF [Hz/s]', 'Mag VA1 [V]',
       'Phase VA1 [rad]', 'Mag VB1 [V]', 'Phase VB1 [rad]', 'Mag VC1 [V]',
       'Phase VC1 [rad]']



default_dic = {'Latency [s]' :0, 'Frequency [Hz]':0, 'ROCOF [Hz/s]':0, 'Mag VA1 [V]':0,
       'Phase VA1 [rad]':0, 'Mag VB1 [V]':0, 'Phase VB1 [rad]':0, 'Mag VC1 [V]':0,
       'Phase VC1 [rad]':0}
PMUIDs=["01","02","03","04","05","06","10"]
for PMUID in PMUIDs:
    
    df = pd.DataFrame()
    print(PMUID)
    
    for hour in range(24):

        file_name = f"2019-03-15_{hour:02}h_UTC_PMUID{PMUID}.txt"
        file_dir = data_dir+file_name
        current_dataset = pd.read_csv(file_dir, skiprows=2,index_col = False,sep="\t")
        current_dataset = current_dataset[data_columns]
        current_dataset = current_dataset[:180000]
        current_dataset = current_dataset.fillna(0)
        df = pd.concat([df,current_dataset], ignore_index = True)

    for index in range(len(df),4320000):
        df = df.append(default_dic, ignore_index = True)

    df.columns = df.columns+"."+PMUID

    df.to_csv(f"2019-MAR-15/PMUID{PMUID}.csv", index =False)