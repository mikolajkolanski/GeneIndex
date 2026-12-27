from PIL import Image
from tqdm import tqdm
import h5py
import pickle as pkl
from pathlib import Path
import numpy as np

import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2
from torchvision import tv_tensors

from src.m0_ae.encoder import MAEEncoder

IMG_W = 1920
IMG_H = 1600

image_pre_trans = v2.Compose([
    v2.ToImage(), v2.ToDtype(torch.float32, scale=True),
    v2.Resize([IMG_H,IMG_W]),
])

class ScanDatasetPreload(Dataset):
    def __init__(self,image_paths,labels): 
        self.labels = []

        self.images = []

        for image_path,labs in tqdm(list(zip(image_paths,labels)), desc='Loading images to ram'):
            img = Image.open(image_path)
            img.load() # Do not lazy-load
            iw,ih = img.size

            scale_x = IMG_W/iw
            scale_y = IMG_H/ih
            labs = [[x,y,x+w,y+h,act] for [x,y,w,h,act] in labs]
            labs = [[x1*scale_x,y1*scale_y,x2*scale_x,y2*scale_y,act] for [x1,y1,x2,y2,act] in labs]

            img_t = image_pre_trans(img)
            self.images.append(img_t)
            self.labels.append(labs)
        

    def __getitem__(self,idx):
        return tv_tensors.Image(self.images[idx]), {
            "boxes": tv_tensors.BoundingBoxes([i[0:4] for i in self.labels[idx]], format="XYXY", canvas_size=(IMG_H,IMG_W)),
            "labels": torch.tensor([1 if i[-1] is None else 2 for i in self.labels[idx]])
        }
    def __len__(self):
        return len(self.images)

class ScanDataset(Dataset):
    def __init__(self,image_paths,labels): 
        self.labels = labels
        self.image_paths = image_paths
        self.len = len(image_paths)
        

    def __getitem__(self,idx):
        if idx>=self.len:
            raise IndexError
        
        img = Image.open(self.image_paths[idx])
        img.load()
        iw,ih = img.size

        scale_x = IMG_W/iw
        scale_y = IMG_H/ih
        labs = [[x,y,x+w,y+h,act] for [x,y,w,h,act] in self.labels[idx]]
        labs = [[x1*scale_x,y1*scale_y,x2*scale_x,y2*scale_y,act] for [x1,y1,x2,y2,act] in labs]

        img_t = image_pre_trans(img)

        boxes = torch.tensor(
            [i[0:4] for i in labs],
            dtype=torch.float32
        ).reshape(-1, 4)

        labels = torch.tensor(
            [1 if i[-1] is None else 2 for i in labs],
            dtype=torch.int64
        )

        return tv_tensors.Image(img_t), {
            "boxes": tv_tensors.BoundingBoxes(
                boxes,
                format="XYXY",
                canvas_size=(IMG_H, IMG_W)
            ),
            "labels": labels
        }
    
    def __len__(self):
        return self.len
    
class BackboneFeatureExtract(Dataset):
    def __init__(self, feat_file_path: Path, labs_file_path: Path, dataset=None, encoder: MAEEncoder=None, device='cpu', override=False):
        self.feat_file_path = feat_file_path
        self.labs_file_path = labs_file_path
        self.labels = []

        if not self.feat_file_path.exists() or override:
            assert encoder is not None, 'Encoder must not be empty to generate dataset.'
            assert dataset is not None, 'Dataset must not be empty to generate dataset.'

            with torch.no_grad():
                feats = encoder(dataset[0][0].unsqueeze(0).to(device)).squeeze(0)  # [N, 384, 32, 32]
                d_model, feats_h, feats_w = feats.size()

            with h5py.File(self.feat_file_path, "w") as f:
                dst = f.create_dataset(
                    'features', 
                    shape=(len(dataset), d_model, feats_h, feats_w), 
                    dtype=np.float32,
                    chunks=(1, d_model, feats_h, feats_w)
                )

                for z, (img, labs) in enumerate(tqdm(dataset, total=len(dataset))):
                    self.labels.append(labs)

                    with torch.no_grad():
                        feats = encoder(img.unsqueeze(0).to(device), mask_perc=0).squeeze(0).cpu()  
                    del img

                    dst[z] = feats

            pkl.dump(self.labels, self.labs_file_path.open('wb'))
        else:
            self.labels = pkl.load(self.labs_file_path.open('rb'))

        self.file = h5py.File(self.feat_file_path, "r")
    def __getitem__(self, idx):
        return tv_tensors.Image(self.file['features'][idx]), {
            "boxes": tv_tensors.BoundingBoxes(self.labels[idx]['boxes'], format="XYXY", canvas_size=(IMG_H,IMG_W)),
            "labels": torch.tensor(self.labels[idx]['labels'])
        }
    
    def __len__(self):
        return len(self.labels)
    def __delete__(self, instance):
        self.file.close()