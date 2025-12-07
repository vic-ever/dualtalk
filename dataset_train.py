import os
import librosa
import numpy as np
import torch
import torch.utils.data as data
from torch.utils.data.dataloader import DataLoader
import random
from tqdm import tqdm
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Processor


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
        exp1 = self.data[index]['exp1']
        jawpose1 = self.data[index]['jawpose1']
        neck1 = self.data[index]['neck1']
        
        parts = file_name.rsplit('_', 1)
        if len(parts) > 1 and parts[1].isdigit():
            slice_idx = int(parts[1])
            other_speaker_base = parts[0]
        else:
            slice_idx = 0
            other_speaker_base = file_name
        
        if 'base_name' in self.data[index]:
            other_speaker_base = self.data[index]['base_name']
        
        unitalker_single_path = os.path.join(self.unitalker_single_dir, f'{other_speaker_base}.pt')
        
        if not os.path.exists(unitalker_single_path):
            raise FileNotFoundError(f"UniTalker file not found: {unitalker_single_path}")
        
        single_data = torch.load(unitalker_single_path)
        
        start_frame = slice_idx * self.time_len
        end_frame = start_frame + self.time_len
        
        if start_frame >= single_data.shape[0]:
            print(f"Warning: start_frame {start_frame} >= total_frames {single_data.shape[0]} for {other_speaker_base}")
            single_data_slice = single_data[-1:].repeat(self.time_len, 1)
        elif end_frame > single_data.shape[0]:
            available = single_data[start_frame:]
            padding_len = self.time_len - available.shape[0]
            single_data_slice = torch.cat([available, available[-1:].repeat(padding_len, 1)], dim=0)
        else:
            single_data_slice = single_data[start_frame:end_frame]
        
        current_frames = exp1.shape[0]
        if single_data_slice.shape[0] != current_frames:
            if single_data_slice.shape[0] < current_frames:
                padding_len = current_frames - single_data_slice.shape[0]
                single_data_slice = torch.cat([single_data_slice, single_data_slice[-1:].repeat(padding_len, 1)], dim=0)
            else:
                single_data_slice = single_data_slice[:current_frames]
        
        exp2_single = single_data_slice[:, :50]
        jawpose2_single = single_data_slice[:, 50:53]
        neck2_single = torch.zeros_like(jawpose2_single)

        return file_name, audio1, audio2, exp1, jawpose1, neck1, exp2_single, jawpose2_single, neck2_single

    def __len__(self):
        return self.len


def get_metadata(data_path, scale):
    data = []
    if scale == "large":
        processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-large-960h-lv60-self")
    else:
        processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")

    for npz_path in tqdm(os.listdir(data_path), desc='load data'):
        if npz_path.endswith('.npz'):
            fileshort_name = npz_path.replace('.npz', '')
            
            npz_disk_path1 = os.path.join(data_path, npz_path)
            if not os.path.exists(npz_disk_path1):
                continue
            flame_parms1 = np.load(npz_disk_path1)

            wav_path1 = os.path.join(data_path, fileshort_name + '.wav')
            if not os.path.exists(wav_path1):
                continue
            speech_array, sampling_rate = librosa.load(wav_path1, sr=16000)
            audio1 = np.squeeze(processor(speech_array, sampling_rate=16000).input_values)

            exp1 = torch.from_numpy(flame_parms1['exp'])
            jawpose1 = torch.from_numpy(flame_parms1['pose'][:, 3:])
            neck1 = torch.from_numpy(flame_parms1['pose'][:, :3])

            if fileshort_name.endswith('speaker1'):
                other_speaker_name = fileshort_name.replace('speaker1', 'speaker2')
            elif fileshort_name.endswith('speaker2'):
                other_speaker_name = fileshort_name.replace('speaker2', 'speaker1')
            else:
                continue

            wav_path2 = os.path.join(data_path, other_speaker_name + '.wav')
            if not os.path.exists(wav_path2):
                continue
            speech_array, sampling_rate = librosa.load(wav_path2, sr=16000)
            audio2 = np.squeeze(processor(speech_array, sampling_rate=16000).input_values)

            time_len = 200

            if exp1.shape[0] >= time_len:
                for i in range(exp1.shape[0] // time_len):
                    file_meta_dict = dict()
                    file_meta_dict["exp1"] = exp1[i * time_len:(i + 1) * time_len]
                    file_meta_dict["jawpose1"] = jawpose1[i * time_len:(i + 1) * time_len]
                    file_meta_dict["neck1"] = neck1[i * time_len:(i + 1) * time_len]
                    file_meta_dict["base_name"] = other_speaker_name
                    file_meta_dict["name"] = other_speaker_name + '_' + str(i)
                    audio_start = int(i * time_len / 25 * 16000)
                    audio_end = int((i + 1) * time_len / 25 * 16000)
                    
                    if audio_end <= len(audio1) and audio_end <= len(audio2):
                        file_meta_dict["audio1"] = audio1[audio_start:audio_end]
                        file_meta_dict["audio2"] = audio2[audio_start:audio_end]
                        data.append(file_meta_dict)
            else:
                continue
    return data

def read_data(args):
    print("Loading data...")
    random.seed(args.seed)
    train_meta_list = []
    val_meta_list = []
    test_meta_list = []

    train_meta_list += get_metadata(args.train_data_path, args.scale)
    val_meta_list += get_metadata(args.val_data_path, args.scale)
    if args.test_data_path is not None:
        test_meta_list += get_metadata(args.test_data_path, args.scale)

    print('{} sequences in train set; {} sequences in val set; {} sequences in test set'.format(
        len(train_meta_list), len(val_meta_list), len(test_meta_list)))
    return train_meta_list, val_meta_list, test_meta_list


def get_loader(args):
    dataset = dict()

    process_dir = '/nvme0/dualtalk/data/cache'
    os.makedirs(process_dir, exist_ok=True)

    if args.debug:
        train_pt = os.path.join(process_dir, 'train_unitalker_debug.pt')
        val_pt = os.path.join(process_dir, 'val_unitalker_debug.pt')
    else:
        train_pt = os.path.join(process_dir, 'train_unitalker.pt')
        val_pt = os.path.join(process_dir, 'val_unitalker.pt')

    if not os.path.exists(train_pt) or not os.path.exists(val_pt):
        print('Preprocessing data...')
        train_data, val_data, test_data = read_data(args)

        if args.debug:
            train_data = train_data[:100]
            val_data = val_data[:max(50, args.batch_size * 2)]

        torch.save(train_data, train_pt)
        torch.save(val_data, val_pt)
    else:
        from time import time
        print('Loading preprocessed data...')
        start_time = time()
        train_data = torch.load(train_pt)
        print('train_data length:', len(train_data), 'time:', time() - start_time)

        start_time = time()
        val_data = torch.load(val_pt)
        print('val_data length:', len(val_data), 'time:', time() - start_time)
        
        if args.debug:
            val_data = val_data[:max(50, args.batch_size * 2)]

    print('Data preparation finished!')

    unitalker_base_dir = getattr(args, 'unitalker_single_dir', '/nvme0/dualtalk/data/unitalker_single')
    train_unitalker_dir = os.path.join(unitalker_base_dir, 'train')
    val_unitalker_dir = os.path.join(unitalker_base_dir, 'test')
    
    if not os.path.exists(train_unitalker_dir):
        raise FileNotFoundError(f"UniTalker train directory not found: {train_unitalker_dir}")
    if not os.path.exists(val_unitalker_dir):
        raise FileNotFoundError(f"UniTalker val directory not found: {val_unitalker_dir}")
    
    train_data = BSDataset(train_data, train_unitalker_dir, "train")
    val_data = BSDataset(val_data, val_unitalker_dir, "val")

    dataset['train'] = DataLoader(
        train_data, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=True
    )
    dataset['val'] = DataLoader(
        val_data, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True, drop_last=True
    )

    if args.test_data_path is not None:
        test_data = np.load(args.test_data_path + "train.npy", allow_pickle=True).tolist()
        test_unitalker_dir = os.path.join(unitalker_base_dir, 'test')
        test_data = BSDataset(test_data, test_unitalker_dir, "test")
        dataset['test'] = DataLoader(
            test_data, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=True, drop_last=True
        )

    return dataset