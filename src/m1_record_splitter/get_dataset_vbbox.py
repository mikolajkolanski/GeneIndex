import json
from pathlib import Path

from src.u1_downloader.vbbox_downloader import fetch_bbox_from_sy_id

DATASETS_FOLDER = Path('src/m1_record_splitter/dataset/')

if __name__=='__main__':
    json.dump(fetch_bbox_from_sy_id(1671,'145',1,'84974'),open(DATASETS_FOLDER / 'vbbox_1' / 'vbbox_dump.json','w')) # 26 / Księgi ziemskie i grodzkie ciechanowskie