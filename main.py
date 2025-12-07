#-*- coding : utf-8-*-
import time
import numpy as np
import argparse
from tqdm import tqdm
import os
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs
from dataset_train import get_loader
from DualTalk import DualTalkModel


def trainer(args, train_loader, dev_loader, model, optimizer, criterion, scheduler, accelerator, epoch, last_train, writer):
    save_path = args.save_path
    if accelerator.is_main_process:
        os.makedirs(save_path, exist_ok=True)

    log_file = os.path.join(save_path, 'training_log.txt')
    iteration = 0

    for e in range(epoch):
        loss_log = []
        exp_loss_log = []
        jaw_loss_log = []
        neck_loss_log = []
        vel_loss_log = []
        model.train()
        optimizer.zero_grad()
        pbar = tqdm(enumerate(train_loader), total=len(train_loader), disable=not accelerator.is_main_process)

        for i, (file_name, audio1, audio2, exp1, jawpose1, neck1, exp2, jawpose2, neck2) in pbar:
            iteration += 1

            audio1 = torch.from_numpy(audio1).float() if isinstance(audio1, np.ndarray) else audio1.float()
            audio2 = torch.from_numpy(audio2).float() if isinstance(audio2, np.ndarray) else audio2.float()
            exp1 = exp1.float()
            jawpose1 = jawpose1.float()
            neck1 = neck1.float()
            exp2 = exp2.float()
            jawpose2 = jawpose2.float()
            neck2 = neck2.float()

            if exp1.shape[1] > args.max_seq_len:
                exp1 = exp1[:, :args.max_seq_len, :]
                jawpose1 = jawpose1[:, :args.max_seq_len, :]
                neck1 = neck1[:, :args.max_seq_len, :]
                audio1 = audio1[:, :int(args.max_seq_len / 25 * 16000)]
            if exp2.shape[1] > args.max_seq_len:
                exp2 = exp2[:, :args.max_seq_len, :]
                jawpose2 = jawpose2[:, :args.max_seq_len, :]
                neck2 = neck2[:, :args.max_seq_len, :]
                audio2 = audio2[:, :int(args.max_seq_len / 25 * 16000)]

            blendshape1 = torch.cat((exp1, jawpose1, neck1), dim=2)
            blendshape2 = torch.cat((exp2, jawpose2, neck2), dim=2)

            bs_output = model(audio1, audio2, blendshape2)

            length = min(bs_output.shape[1], blendshape1.shape[1])
            bs_output = bs_output[:, :length, :]
            blendshape1 = blendshape1[:, :length, :]

            loss1 = criterion(bs_output[:, :, :50], blendshape1[:, :, :50])
            loss_jaw = criterion(bs_output[:, :, 50:53], blendshape1[:, :, 50:53])
            loss_neck = criterion(bs_output[:, :, 53:56], blendshape1[:, :, 53:56])
            gt_vel = blendshape1[:, 1:, :] - blendshape1[:, :-1, :]
            pred_vel = bs_output[:, 1:, :] - bs_output[:, :-1, :]
            loss3 = criterion(pred_vel, gt_vel)
            loss = loss1 + loss_jaw + loss_neck + loss3

            accelerator.backward(loss)
            
            gathered_loss = accelerator.gather(loss.detach())
            gathered_loss1 = accelerator.gather(loss1.detach())
            gathered_loss_jaw = accelerator.gather(loss_jaw.detach())
            gathered_loss_neck = accelerator.gather(loss_neck.detach())
            gathered_loss3 = accelerator.gather(loss3.detach())
            
            if accelerator.is_main_process:
                loss_log.append(gathered_loss.mean().item())
                exp_loss_log.append(gathered_loss1.mean().item())
                jaw_loss_log.append(gathered_loss_jaw.mean().item())
                neck_loss_log.append(gathered_loss_neck.mean().item())
                vel_loss_log.append(gathered_loss3.mean().item()) 

            if (i + 1) % args.gradient_accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad()

            if accelerator.is_main_process:
                current_exp_loss = gathered_loss1.mean().item()
                current_jaw_loss = gathered_loss_jaw.mean().item()
                current_neck_loss = gathered_loss_neck.mean().item()
                current_vel_loss = gathered_loss3.mean().item()
                pbar.set_description(
                    "(Epoch {}, iteration {}) TRAIN LOSS:{:.7f} EXP:{:.4f} JAW:{:.4f} NECK:{:.4f} VEL:{:.4f} LR:{:.7f}".format(
                        (e + 1 + last_train), iteration, np.mean(loss_log) if loss_log else 0.0,
                        current_exp_loss, current_jaw_loss, current_neck_loss, current_vel_loss,
                        scheduler.get_last_lr()[0]))
                
                if writer is not None:
                    writer.add_scalar('Train/step_loss', gathered_loss.mean().item(), iteration)
                    writer.add_scalar('Train/step_exp_loss', current_exp_loss, iteration)
                    writer.add_scalar('Train/step_jaw_loss', current_jaw_loss, iteration)
                    writer.add_scalar('Train/step_neck_loss', current_neck_loss, iteration)
                    writer.add_scalar('Train/step_vel_loss', current_vel_loss, iteration)

            if args.debug and i > 5:
                break

        val_loss_log = []
        val_exp_sum = 0.0
        val_jaw_sum = 0.0
        val_neck_sum = 0.0
        val_count = 0
        model.eval()
        with torch.no_grad():
            for file_name, audio1, audio2, exp1, jawpose1, neck1, exp2, jawpose2, neck2 in dev_loader:
                audio1 = torch.from_numpy(audio1).float() if isinstance(audio1, np.ndarray) else audio1.float()
                audio2 = torch.from_numpy(audio2).float() if isinstance(audio2, np.ndarray) else audio2.float()
                exp1 = exp1.float()
                jawpose1 = jawpose1.float()
                neck1 = neck1.float()
                exp2 = exp2.float()
                jawpose2 = jawpose2.float()
                neck2 = neck2.float()

                if exp1.shape[1] > args.max_seq_len:
                    exp1 = exp1[:, :args.max_seq_len, :]
                    jawpose1 = jawpose1[:, :args.max_seq_len, :]
                    neck1 = neck1[:, :args.max_seq_len, :]
                    audio1 = audio1[:, :int(args.max_seq_len / 25 * 16000)]
                if exp2.shape[1] > args.max_seq_len:
                    exp2 = exp2[:, :args.max_seq_len, :]
                    jawpose2 = jawpose2[:, :args.max_seq_len, :]
                    neck2 = neck2[:, :args.max_seq_len, :]
                    audio2 = audio2[:, :int(args.max_seq_len / 25 * 16000)]

                blendshape1 = torch.cat((exp1, jawpose1, neck1), dim=2)
                blendshape2 = torch.cat((exp2, jawpose2, neck2), dim=2)
                bs_output = model(audio1, audio2, blendshape2)

                length = min(bs_output.shape[1], blendshape1.shape[1])
                bs_output = bs_output[:, :length, :]
                blendshape1 = blendshape1[:, :length, :]

                val_exp = criterion(bs_output[:, :, :50], blendshape1[:, :, :50])
                val_jaw = criterion(bs_output[:, :, 50:53], blendshape1[:, :, 50:53])
                val_neck = criterion(bs_output[:, :, 53:56], blendshape1[:, :, 53:56])
                
                # 使用 accelerator.gather 聚合多卡的验证损失
                gathered_val_exp = accelerator.gather(val_exp.detach())
                gathered_val_jaw = accelerator.gather(val_jaw.detach())
                gathered_val_neck = accelerator.gather(val_neck.detach())
                
                if accelerator.is_main_process:
                    val_loss_log.append(gathered_val_exp.mean().item() + gathered_val_jaw.mean().item() + gathered_val_neck.mean().item())
                    val_exp_sum += gathered_val_exp.mean().item()
                    val_jaw_sum += gathered_val_jaw.mean().item()
                    val_neck_sum += gathered_val_neck.mean().item()
                    val_count += 1

                if args.debug:
                    break

        if accelerator.is_main_process and val_count > 0:
            print("epoch {} val loss:{:.7f}, exp:{:.7f}, jaw:{:.7f}, neck:{:.7f}".format(
                e + 1, np.mean(val_loss_log), val_exp_sum / val_count, val_jaw_sum / val_count,                 val_neck_sum / val_count))

        if writer is not None and len(loss_log) > 0:
            writer.add_scalar('Train/epoch_loss', np.mean(loss_log), e + 1 + last_train)
            writer.add_scalar('Train/epoch_exp_loss', np.mean(exp_loss_log), e + 1 + last_train)
            writer.add_scalar('Train/epoch_jaw_loss', np.mean(jaw_loss_log), e + 1 + last_train)
            writer.add_scalar('Train/epoch_neck_loss', np.mean(neck_loss_log), e + 1 + last_train)
            writer.add_scalar('Train/epoch_vel_loss', np.mean(vel_loss_log), e + 1 + last_train)
            writer.add_scalar('Val/loss', np.mean(val_loss_log) if val_loss_log else 0.0, e + 1 + last_train)
            writer.add_scalar('LR', scheduler.get_last_lr()[0], e + 1 + last_train)

        scheduler.step()

        if (e % 2 == 0 and e >= 1) and accelerator.is_main_process:
            unwrapped_model = accelerator.unwrap_model(model)
            accelerator.save(unwrapped_model.state_dict(), os.path.join(save_path, "model_{}.pth".format(e + last_train)))
            print("Model saved at epoch {}".format(e + last_train))

        if accelerator.is_main_process:
            with open(log_file, 'a') as f:
                f.write(f"Epoch {e + 1 + last_train}, "
                        f"Train Loss: {np.mean(loss_log):.7f}, "
                        f"Val Loss: {np.mean(val_loss_log):.7f}, "
                        f"LR: {scheduler.get_last_lr()[0]:.7f}\n")

        if args.debug:
            break

    return model


def main():
    parser = argparse.ArgumentParser(description='DualTalk Training')
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--train_data_path", type=str, default="./data/train/")
    parser.add_argument("--val_data_path", type=str, default="./data/test/")
    parser.add_argument("--test_data_path", type=str, default=None)
    parser.add_argument("--seed", type=int, default=6666)
    parser.add_argument("--scale", type=str, default="large")
    parser.add_argument("--blendshape_dim", type=int, default=56)
    parser.add_argument("--feature_dim", type=int, default=256)
    parser.add_argument("--period", type=int, default=25)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--max_epoch", type=int, default=1000)
    parser.add_argument("--last_train", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda:1")
    parser.add_argument("--save_path", type=str, default="/nvme0/dualtalk/save_DualTalk")
    parser.add_argument("--result_path", type=str, default="result_DualTalk")
    parser.add_argument("--load_path", type=str, default=None)
    parser.add_argument("--max_seq_len", type=int, default=1800)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--debug", action="store_true", help="debug mode")
    parser.add_argument("--unitalker_single_dir", type=str, default="/nvme0/dualtalk/data/unitalker_single",
                        help="Path to UniTalker single speaker output base directory")
    args = parser.parse_args()

    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        kwargs_handlers=[ddp_kwargs]
    )

    # debug 模式保存路径
    if args.debug:
        args.save_path = args.save_path + '_debug'
        if accelerator.is_main_process:
            print('\n' + '⚠' * 10 + ' Debug Mode ' + '⚠' * 10 + '\n')

    writer = None
    if accelerator.is_main_process:
        os.makedirs(args.save_path, exist_ok=True)
        if not args.debug:
            writer = SummaryWriter(log_dir=os.path.join(args.save_path, 'log'))

    model = DualTalkModel(args)

    if args.load_path is not None:
        try:
            model.load_state_dict(torch.load(args.load_path, map_location='cpu'))
            if accelerator.is_main_process:
                print(f"Model loaded from {args.load_path}")
        except Exception as e:
            print(e)
            print("load model failed, try to load model with strict=False")
            model.load_state_dict(torch.load(args.load_path, map_location='cpu'), strict=False)
            print("load model with strict=False success")

    dataset = get_loader(args)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.8)

    model, optimizer, dataset['train'], dataset['val'], scheduler = accelerator.prepare(
        model, optimizer, dataset['train'], dataset['val'], scheduler
    )

    model = trainer(args, dataset['train'], dataset['val'], model, optimizer, criterion, scheduler,
                    accelerator, args.max_epoch, args.last_train, writer)

    if writer is not None:
        writer.close()


if __name__ == "__main__":
    main()