# === [utils/logger.py] ===

import wandb

class WandbLogger:
    def __init__(self, project_name, config):
        self.run = wandb.init(project=project_name, config=config)

    def log(self, metrics: dict, step: int):
        wandb.log(metrics, step=step)

    def watch(self, model):
        wandb.watch(model)

    def finish(self):
        wandb.finish()
