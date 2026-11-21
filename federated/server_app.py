"""pytorchexample: A Flower / PyTorch app."""

import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, MetricRecord
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg

from model import TargetCNN as Net
from federated.task import load_global_val, test
from results import HistoryLogger, save_json

# Create ServerApp
app = ServerApp()


@app.main()
def main(grid: Grid, context: Context) -> None:
    """Main entry point for the ServerApp."""

    # Output Saving
    out = context.run_config["output-dir"]
    save_json(out, "config.json", {"method": "federated", **dict(context.run_config)})
    history = HistoryLogger(out)

    # Read run config
    fraction_evaluate: float = context.run_config["fraction-evaluate"]
    num_rounds: int = context.run_config["num-server-rounds"]
    lr: float = context.run_config["learning-rate"]

    # Load global model
    global_model = Net()
    arrays = ArrayRecord(global_model.state_dict())

    # Initialize FedAvg strategy
    strategy = FedAvg(fraction_evaluate=fraction_evaluate)

    # Start strategy, run FedAvg for `num_rounds`
    result = strategy.start(
        grid=grid,
        initial_arrays=arrays,
        train_config=ConfigRecord({"lr": lr}),
        num_rounds=num_rounds,
        evaluate_fn=lambda rnd, arr: global_evaluate(rnd, arr, history),
    )

    torch.save(result.arrays.to_torch_state_dict(), f"{out}/final_model.pt")


def global_evaluate(server_round: int, arrays: ArrayRecord, history) -> MetricRecord:
    """Evaluate model on central data."""

    # Load the model and initialize it with the received weights
    model = Net()
    model.load_state_dict(arrays.to_torch_state_dict())
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # Load global validation set
    val_dataloader = load_global_val()

    # Evaluate the global model on the test set
    val_loss, val_acc = test(model, val_dataloader, device)

    # Log history
    history.log(step=server_round, val_loss=val_loss, val_acc=val_acc)
    
    # Return the evaluation metrics
    return MetricRecord({"accuracy": val_acc, "loss": val_loss})
