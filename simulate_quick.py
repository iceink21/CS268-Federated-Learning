"""Quick FL simulation — 10 rounds, captures per-round accuracy for report."""

import json
from pathlib import Path

from flwr.common import Context, RecordDict
from flwr.common.config import get_fused_config_from_dir
from flwr.common.telemetry import EventType
from flwr.common.typing import Run, RunStatus
from flwr.simulation.run_simulation import _run_simulation
from flwr.superlink.federation.noop_federation_manager import NOOP_FEDERATION

from pytorchexample.server_app import app as server_app
from pytorchexample.client_app import app as client_app

RUN_ID = 1
APP_DIR = str(Path(__file__).parent.resolve())
NUM_CLIENTS = 5
DEMO_OVERRIDES = {
    "num-server-rounds": 10,
}

if __name__ == "__main__":
    run = Run(
        run_id=RUN_ID,
        fab_id="flwrlabs/quickstart-pytorch",
        fab_version="1.1.4",
        fab_hash="",
        override_config=DEMO_OVERRIDES,
        pending_at="", starting_at="", running_at="", finished_at="",
        status=RunStatus(status="running", sub_status="", details=""),
        flwr_aid="",
        federation=NOOP_FEDERATION,
        primary_task_id=None,
        bytes_sent=0, bytes_recv=0, clientapp_runtime=0.0,
    )

    run_config = get_fused_config_from_dir(Path(APP_DIR), run.override_config)

    server_context = Context(
        run_id=RUN_ID,
        node_id=0,
        node_config={},
        state=RecordDict(),
        run_config=run_config,
    )

    _run_simulation(
        num_supernodes=NUM_CLIENTS,
        exit_event=EventType.PYTHON_API_RUN_SIMULATION_LEAVE,
        client_app=client_app,
        server_app=server_app,
        server_app_context=server_context,
        app_dir=APP_DIR,
        run=run,
        is_app=True,
    )
