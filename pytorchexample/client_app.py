"""Flower ClientApp for local CIFAR-10 training and evaluation."""

from __future__ import annotations

from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from pytorchexample.config import get_config
from pytorchexample.model import Net, pick_device
from pytorchexample.task import load_data, seed_everything
from pytorchexample.task import test as test_fn
from pytorchexample.task import train as train_fn

app = ClientApp()


@app.train()
def train(msg: Message, context: Context) -> Message:
    """Train the received global model on one client's local partition."""

    partition_id = int(context.node_config["partition-id"])
    num_partitions = int(context.node_config["num-partitions"])
    batch_size = get_config(context.run_config, "batch-size")
    local_epochs = get_config(context.run_config, "local-epochs")
    seed = get_config(context.run_config, "seed")
    device = pick_device(get_config(context.run_config, "device"))
    max_train_samples = get_config(context.run_config, "max-train-samples")
    max_validation_samples = get_config(
        context.run_config, "max-validation-samples"
    )

    seed_everything(seed + partition_id)
    model = Net()
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict(), strict=True)

    trainloader, _ = load_data(
        partition_id=partition_id,
        num_partitions=num_partitions,
        batch_size=batch_size,
        seed=seed,
        max_train_samples=max_train_samples,
        max_validation_samples=max_validation_samples,
    )
    train_loss = train_fn(
        model,
        trainloader,
        local_epochs,
        float(msg.content["config"]["lr"]),
        device,
    )

    content = RecordDict(
        {
            "arrays": ArrayRecord(model.state_dict()),
            "metrics": MetricRecord(
                {
                    "train_loss": train_loss,
                    "num-examples": len(trainloader.dataset),
                }
            ),
        }
    )
    return Message(content=content, reply_to=msg)


@app.evaluate()
def evaluate(msg: Message, context: Context) -> Message:
    """Evaluate the received global model on one client's validation split."""

    partition_id = int(context.node_config["partition-id"])
    num_partitions = int(context.node_config["num-partitions"])
    batch_size = get_config(context.run_config, "batch-size")
    seed = get_config(context.run_config, "seed")
    device = pick_device(get_config(context.run_config, "device"))
    max_train_samples = get_config(context.run_config, "max-train-samples")
    max_validation_samples = get_config(
        context.run_config, "max-validation-samples"
    )

    model = Net()
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict(), strict=True)
    _, valloader = load_data(
        partition_id=partition_id,
        num_partitions=num_partitions,
        batch_size=batch_size,
        seed=seed,
        max_train_samples=max_train_samples,
        max_validation_samples=max_validation_samples,
    )
    eval_loss, eval_acc = test_fn(model, valloader, device)

    content = RecordDict(
        {
            "metrics": MetricRecord(
                {
                    "eval_loss": eval_loss,
                    "eval_acc": eval_acc,
                    "num-examples": len(valloader.dataset),
                }
            )
        }
    )
    return Message(content=content, reply_to=msg)
