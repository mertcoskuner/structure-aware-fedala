import torch
from openfgl.flcore.base import BaseServer

class FedALAServer(BaseServer):
    """FedALA server: sample-weighted averaging, weighted by sample count times average
    degree under option 1.
    """
    
    def __init__(self, args, global_data, data_dir, message_pool, device):
        super(FedALAServer, self).__init__(args, global_data, data_dir, message_pool, device)
        self.fedala_sa_option = getattr(args, 'fedala_sa_option', None)
    
    def execute(self):
        """Aggregate the sampled clients' weights into the global model."""
        with torch.no_grad():
            total_weight = 0.0
            client_weights = {}
            
            for client_id in self.message_pool["sampled_clients"]:
                msg = self.message_pool[f"client_{client_id}"]
                num_samples = msg["num_samples"]
                
                if self.fedala_sa_option == 1 and "avg_degree" in msg:
                    weight = num_samples * msg["avg_degree"]
                else:
                    weight = num_samples
                
                client_weights[client_id] = weight
                total_weight += weight
            
            for it, client_id in enumerate(self.message_pool["sampled_clients"]):
                weight = client_weights[client_id] / total_weight
                
                for (local_param, global_param) in zip(
                    self.message_pool[f"client_{client_id}"]["weight"],
                    self.task.model.parameters()
                ):
                    if it == 0:
                        global_param.data.copy_(weight * local_param)
                    else:
                        global_param.data += weight * local_param
    
    def send_message(self):
        """Broadcast the global model weights."""
        self.message_pool["server"] = {
            "weight": list(self.task.model.parameters())
        }

