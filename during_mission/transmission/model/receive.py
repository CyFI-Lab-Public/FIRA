import socket
import pickle
import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2
import re


def get_module_by_name(model, layer_name):
    tokens = re.findall(r'\w+|\[\d+\]', layer_name)
    module = model
    for token in tokens:
        if token.startswith('['):
            index = int(token[1:-1])
            module = module[index]
        else:
            module = getattr(module, token)
    return module


def receive_pkl_data(udp_port):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(('', udp_port))
    
    chunks = {}
    total_chunks = 0
    
    while True:
        data, addr = sock.recvfrom(65536)
        header, chunk = data.split(b";", 1)
        current, total = map(int, header.decode().split("/"))
        
        chunks[current] = chunk
        total_chunks = total
        
        if len(chunks) == total_chunks:
            break
    
    reconstructed = b"".join(chunks[i] for i in range(1, total_chunks + 1))
    data = pickle.loads(reconstructed)
    
    sock.close()
    return data


def update_model_with_neurons(target_model, neuron_data):
    config_info = neuron_data['config_info']
    target_layers = config_info['target_layers']
    neurons = neuron_data['neuron_data']
    
    for idx, layer_name in enumerate(target_layers):
        if layer_name.startswith('model.'):
            clean_layer_name = layer_name[len('model.'):]
        else:
            clean_layer_name = layer_name
        
        if clean_layer_name not in neurons:
            continue
            
        target_layer = get_module_by_name(target_model, clean_layer_name)
        layer_neurons = neurons[clean_layer_name]['unique_neurons']
        
        for neuron_idx_str, neuron_info in layer_neurons.items():
            neuron_idx = int(neuron_idx_str)
            
            target_layer.weight.data[neuron_idx] = torch.tensor(neuron_info['weight'])
            
            if target_layer.bias is not None and neuron_info['bias'] is not None:
                target_layer.bias.data[neuron_idx] = torch.tensor(neuron_info['bias'])
    
    return target_model


def main():
    udp_port = 9999
    target_model_path = 'model.pth'
    output_model_path = 'updated_model.pth'
    output_dim = 2
    
    target_model = mobilenet_v2()
    target_model.classifier[1] = nn.Linear(1280, output_dim)
    target_model.load_state_dict(torch.load(target_model_path))
    
    neuron_data = receive_pkl_data(udp_port)
    
    updated_model = update_model_with_neurons(target_model, neuron_data)
    
    torch.save(updated_model.state_dict(), output_model_path)


if __name__ == '__main__':
    main()