import os.path
from datasets.cdataset import cdataset
import cv2

import random
import numpy as np
import torch
from torchvision import transforms


def normalization(data, norm_type="standard"):
    if norm_type == "standard":
        mean = [0.5]
        std = [0.5]
    elif norm_type == 'imagenet':
        mean = [0.485]  # 可以根据实际情况调整
        std = [0.229]   # 可以根据实际情况调整
    else:
        raise NotImplementedError("norm_type mismatched!")

    transform = transforms.Normalize(mean, std, inplace=False)
    return transform(data)


class heatmapDataset(cdataset):
    def __init__(self, config):
        cdataset.__init__(self, config)
        self.input_paths = [os.path.join(config['dataroot'], f"{i}/",str.upper(config['status']) + "_INPUT")
                            for i in range(10, 16)]
        self.heatmap_paths = os.path.join(config['dataroot'], "10/",str.upper(config['status'])+"_HEATMAP")
        self.labels = np.load(os.path.join(config['dataroot'],"10/",str.upper(config['status'])+"_LABEL"+".npy"))
        self.dataset_len = len(os.listdir(self.input_paths[0]))
        self.config = config


    def __getitem__(self, index):
        image_input_show = cv2.imread(os.path.join(self.input_paths[5], str(index + 1) + ".png")).astype(np.float)
        print("img")
        image_inputs = [cv2.imread(os.path.join(path, str(index + 1) + ".png"), cv2.IMREAD_GRAYSCALE).astype(np.float)
                       for path in self.input_paths]
        print(image_inputs[0])
        image_heatmap = cv2.imread(os.path.join(self.heatmap_paths,str(index+1)+".png"),cv2.IMREAD_GRAYSCALE).astype(np.float)
        kpoint = self.labels[index+1]

        image_input = [normalization(torch.from_numpy(img).unsqueeze(0).float() / 255,str(self.config['norm_type'])) for img in image_inputs]
        image_heatmap = torch.from_numpy(image_heatmap).unsqueeze(0).float()
        image_input_show = torch.from_numpy(image_input_show).permute(2, 0, 1).float() / 255.
        print("tensor")
        image_heatmap = image_heatmap / 255.
        image_input = torch.cat(image_input,dim=0)
        print(image_input[0])
        label = torch.Tensor([kpoint[0],kpoint[1]]).float()

        return {'IMAGE': image_input,
                'IMAGE_SHOW':image_input_show,
                'HEATMAP':image_heatmap,
                "LABEL": label,
                "PATH": index+1
                }


    def __len__(self):
        return self.dataset_len
