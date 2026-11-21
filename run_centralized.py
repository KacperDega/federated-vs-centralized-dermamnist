import argparse
import torch

from dataset import get_dataloaders
from model import TargetCNN
from train import train
from results import HistoryLogger, save_json
from federated.task import test
from config import load_config


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    out = p.parse_args().out

    cfg = load_config()
    torch.manual_seed(cfg["seed"])
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader, _, _ = get_dataloaders(batch_size=cfg["batch-size"])
    model = TargetCNN()

    save_json(out, "config.json", {"method": "centralized", **cfg})
    history = HistoryLogger(out)

    def on_epoch_end(epoch, tr_loss, tr_acc):
        val_loss, val_acc = test(model, val_loader, device)
        history.log(step=epoch, train_loss=tr_loss, train_acc=tr_acc,
                    val_loss=val_loss, val_acc=val_acc)
        print(f"epoch {epoch}: train_loss={tr_loss:.4f} val_acc={val_acc:.4f}")

    train(model, train_loader, cfg["central-epochs"], cfg["learning-rate"], device, on_epoch_end=on_epoch_end)
    torch.save(model.state_dict(), f"{out}/final_model.pt")


if __name__ == "__main__":
    main()