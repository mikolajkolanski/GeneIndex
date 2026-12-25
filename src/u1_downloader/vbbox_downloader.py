import logging
import time
import threading
import math

import numpy as np
import requests
import pandas as pd
from tqdm import tqdm
from bs4 import BeautifulSoup
import requests
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
from stem import Signal
from stem.control import Controller
from stem import SocketError
from requests.exceptions import ReadTimeout
import json
import pickle

from src.u1_downloader.images_downloader import get_filenames
from src.types import *
from src.u1_downloader.general_downloader import get

def _fetch_bbox(gid:GID,sgid:SGID,vol:VOL,sy_id,filename):
    r = get(f'https://skanoteka.genealodzy.pl/?op=sel&opd=list&sy_id={sy_id}&filename={filename}.jpg')
    r = json.loads(r)

    out = []
    for sel in r['selections']:
        out.append({
            'gid': gid,
            'sgid': sgid,
            'vol': vol,
            'filename': filename,
            'x': sel['sel_x'],
            'y': sel['sel_y'],
            'width': sel['sel_width'],
            'height': sel['sel_height'],
            'rec_number': sel['rec_number'],
        })
    
    return out

def fetch_bbox_from_sy_id(gid:GID,sgid:SGID,vol:VOL,sy_id,percentage=1):
    """Downloads all images in given volume and saves in into 'path' directory"""

    filenames = get_filenames(gid,sgid,vol)
    if percentage != 1:
        selected = np.random.random(len(filenames)) < percentage
        filenames = pd.Series(filenames).sample(selected.sum())

    data_combined = []

    with ThreadPoolExecutor(max_workers=30) as executor:
        futures = {executor.submit(_fetch_bbox, gid,sgid,vol,sy_id,filename): filename for filename in filenames}

        with tqdm(total=len(filenames), desc=f'Downloading bboxes from gid{gid} sgid{sgid} vol{vol} sy_id{sy_id}') as t:
            for future in as_completed(futures):
                result = future.result()

                if result is not None:
                    data_combined.append(result) # append because we want image bboxs grouped together
            
                t.set_postfix_str(f'Downloaded {len(data_combined)} bboxes')
                t.update(1)

    return data_combined

# json.dump(fetch_bbox_from_sy_id(1671,'145',1,'84974'),open('bbox_dump.json','w'))

# {"sel_id": 23638, "sel_record_id": 14673, "sel_zs_id": 1671, "sel_sy_id": 84974, "sel_kt_id": null, "sel_filename": "065.jpg", "sel_x": 733, "sel_y": 258, "sel_width": 1927, "sel_height": 3554, "sel_uid": 79710, "sel_created": "2026-03-25 21:40:29", "sel_updated": "2026-03-25 21:40:29", "rec_number": 168, "rec_name": "Quietatio \u0141opacki Radzicki", "rec_status": "processed"},