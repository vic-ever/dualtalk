import os
import numpy as np
import torch
import torch.utils.data as data
import torchaudio
from torch.utils.data.dataloader import DataLoader
import random
import torch.nn.functional as F
from transformers import Wav2Vec2FeatureExtractor,Wav2Vec2Processor
import librosa
from tqdm import tqdm

class BSDataset(data.Dataset):
    def __init__(self, data, unitalker_single_dir, data_type='None'):
        self.data = data
        self.len = len(self.data)
        self.data_type = data_type
        self.unitalker_single_dir = unitalker_single_dir
        self.time_len = 200

    def __getitem__(self, index):
        file_name = self.data[index]['name']
        audio1 = self.data[index]['audio1']
        audio2 = self.data[index]['audio2']
        
        other_speaker_base = file_name
        if 'base_name' in self.data[index]:
            other_speaker_base = self.data[index]['base_name']
        
        unitalker_single_path = os.path.join(self.unitalker_single_dir, f'{other_speaker_base}.pt')
        
        if not os.path.exists(unitalker_single_path):
            raise FileNotFoundError(f"UniTalker file not found: {unitalker_single_path}")
        
        single_data = torch.load(unitalker_single_path)
        
        if single_data.shape[0] > 0:
            single_data_slice = single_data
        else:
            raise ValueError(f"UniTalker data is empty for {other_speaker_base}")
        
        exp2 = single_data_slice[:, :50]
        jawpose2 = single_data_slice[:, 50:53]
        neck2 = torch.zeros_like(jawpose2)
        
        return file_name, audio1, audio2, exp2, jawpose2, neck2

    def __len__(self):
        return self.len


def get_metadata(data_path,scale):
    data = []
    if scale == "large":
        processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-large-960h-lv60-self")
    else:
        processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")

    for wav_path in tqdm(os.listdir(data_path)):
        if wav_path.endswith('.wav'):
            fileshort_name = wav_path.split('.')[0]
            file_meta_dict = dict()
            
            wav_path1 = os.path.join(data_path,wav_path)
            if not os.path.exists(wav_path1):
                print("lack of",wav_path1)
                continue
            speech_array, sampling_rate = librosa.load(wav_path1, sr=16000)
            audio1 = np.squeeze(processor(speech_array, sampling_rate=16000).input_values)

            if fileshort_name.endswith('speaker1'):
                fileshort_name = fileshort_name.replace('speaker1', 'speaker2')
            elif fileshort_name.endswith('speaker2'):
                fileshort_name = fileshort_name.replace('speaker2', 'speaker1')
            
            wav_path2 = os.path.join(data_path,fileshort_name + '.wav')
            if not os.path.exists(wav_path2):
                print("lack of",wav_path2)
                continue
            speech_array, sampling_rate = librosa.load(wav_path2, sr=16000)
            audio2 = np.squeeze(processor(speech_array, sampling_rate=16000).input_values)
            
            file_meta_dict["audio1"] = audio1
            file_meta_dict["audio2"] = audio2
            file_meta_dict["name"] = fileshort_name
            file_meta_dict["base_name"] = fileshort_name

            data.append(file_meta_dict)

    return data


def read_data(args):
    print("Loading data...")
    random.seed(args.seed)
    test_meta_list = []
    test_meta_list += get_metadata(args.test_data_path,args.scale)
    print('{} sequences in test set'.format(len(test_meta_list)))
    return  test_meta_list


def get_loader(args):
    dataset = dict()
    
    test_data = read_data(args)
    
    unitalker_base_dir = getattr(args, 'unitalker_single_dir', '/nvme0/dualtalk/data/unitalker_single')
    test_unitalker_dir = os.path.join(unitalker_base_dir, 'test')
    
    if not os.path.exists(test_unitalker_dir):
        raise FileNotFoundError(f"UniTalker test directory not found: {test_unitalker_dir}")
    
    test_data = BSDataset(test_data, test_unitalker_dir, "test")

    dataset['test'] = DataLoader(
        test_data, 
        batch_size=args.batch_size, 
        shuffle=False, 
        num_workers=args.num_workers, 
        pin_memory=True, 
        drop_last=True
    )

    return dataset
