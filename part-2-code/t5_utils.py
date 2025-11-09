import os

import torch

import transformers
from transformers import T5ForConditionalGeneration, T5Config
from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS
import wandb

DEVICE = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

def setup_wandb(args):
    # Implement this if you wish to use wandb in your experiments
    pass

from transformers import T5ForConditionalGeneration, T5Tokenizer, T5Config

def initialize_model(args):
    model = T5ForConditionalGeneration.from_pretrained("t5-small").to(DEVICE)
    
    if getattr(args, "resume_from_checkpoint", None):
        print(f"Loading model weights from: {args.resume_from_checkpoint}")
        state_dict = torch.load(args.resume_from_checkpoint, map_location=DEVICE)
        model.load_state_dict(state_dict)
    
    # Unfreeze / freeze layers same as before
    for param in model.encoder.parameters():
        param.requires_grad = False
    if getattr(args, "unfreeze_last_n_encoder_layers", None):
        encoder_layers = model.encoder.block
        for layer in encoder_layers[-args.unfreeze_last_n_encoder_layers:]:
            for param in layer.parameters():
                param.requires_grad = True
    for param in model.decoder.parameters():
        param.requires_grad = True
    for param in model.lm_head.parameters():
        param.requires_grad = True

    return model




def mkdir(dirpath):
    if not os.path.exists(dirpath):
        try:
            os.makedirs(dirpath)
        except FileExistsError:
            pass

def save_model(checkpoint_dir, model, best=False):
    # Save model checkpoint to be able to load the model later
    os.makedirs(checkpoint_dir, exist_ok=True)
    filename = "best_model.pt" if best else "last_model.pt"
    save_path = os.path.join(checkpoint_dir, filename)
    torch.save(model.state_dict(), save_path)
    print(f"Model {'best' if best else 'last'} checkpoint saved at {save_path}")
    
def load_model_from_checkpoint(args, best):
    model_type = 'ft' if args.finetune else 'scr'
    checkpoint_dir = os.path.join('checkpoints', f'{model_type}_experiments', args.experiment_name)
    filename = "best_model.pt" if best else "last_model.pt"
    load_path = os.path.join(checkpoint_dir, filename)
    if not os.path.exists(load_path):
        raise FileNotFoundError(f"Checkpoint not found: {load_path}")
    # Initialize the model from pretrained T5-small
    model = T5ForConditionalGeneration.from_pretrained("t5-small")
    model.load_state_dict(torch.load(load_path, map_location=torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')))
    model.to(torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu'))
    model.eval()  # Set to evaluation mode
    print(f"Loaded {'best' if best else 'last'} model from {load_path}")
    return model
    
def initialize_optimizer_and_scheduler(args, model, epoch_length):
    optimizer = initialize_optimizer(args, model)
    scheduler = initialize_scheduler(args, optimizer, epoch_length)
    return optimizer, scheduler

def initialize_optimizer(args, model):
    decay_parameters = get_parameter_names(model, transformers.pytorch_utils.ALL_LAYERNORM_LAYERS)
    decay_parameters = [name for name in decay_parameters if "bias" not in name]
    optimizer_grouped_parameters = [
        {
            "params": [
                p for n, p in model.named_parameters() if (n in decay_parameters and p.requires_grad)
            ],
            "weight_decay": args.weight_decay,
        },
        {
            "params": [
                p for n, p in model.named_parameters() if (n not in decay_parameters and p.requires_grad)
            ],
            "weight_decay": 0.0,
        },
    ]

    if args.optimizer_type == "AdamW":
        optimizer = torch.optim.AdamW(
            optimizer_grouped_parameters, lr=args.learning_rate, eps=1e-8, betas=(0.9, 0.999)
        )
    else:
        pass

    return optimizer
        
def initialize_scheduler(args, optimizer, epoch_length):
    num_training_steps = epoch_length * args.max_n_epochs
    num_warmup_steps = epoch_length * args.num_warmup_epochs

    if args.scheduler_type == "none":
        return None
    elif args.scheduler_type == "cosine":
        return transformers.get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps)
    elif args.scheduler_type == "linear":
        return transformers.get_linear_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps)
    else:
        raise NotImplementedError

def get_parameter_names(model, forbidden_layer_types):
    result = []
    for name, child in model.named_children():
        result += [
            f"{name}.{n}"
            for n in get_parameter_names(child, forbidden_layer_types)
            if not isinstance(child, tuple(forbidden_layer_types))
        ]
    # Add model specific parameters (defined with nn.Parameter) since they are not in any child.
    result += list(model._parameters.keys())
    return result

