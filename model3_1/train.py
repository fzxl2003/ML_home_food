import argparse
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data import create_cuisine_datasets
from .model import CuisineClassifier_Transformer
import time
from torch.utils.tensorboard import SummaryWriter

def parse_args(argv=None):
    parser = argparse.ArgumentParser()

    parser.add_argument('--train_path', type=str, default='data/train.json')
    parser.add_argument('--test_path', type=str, default='data/test.json')
    parser.add_argument('--model_path', type=str, default='./models/model3_1_'+time.strftime("%Y%m%d-%H%M%S")+'.pth')
    parser.add_argument('--output_path', type=str, default='./results/model3_1_'+time.strftime("%Y%m%d-%H%M%S")+'.csv')
    parser.add_argument('--device', type=str, default='cuda:0')

    parser.add_argument('--do_train', action='store_true', default=True)
    parser.add_argument('--load_model', action='store_true', default=False)
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--learning_rate', type=float, default=3e-4)
    parser.add_argument('--batch_size', type=int, default=64)

    parser.add_argument('--embedding_dim', type=int, default=256)
    parser.add_argument('--hidden_dim', type=int, default=256)
    parser.add_argument('--num_heads', type=int, default=4)
    parser.add_argument('--num_layers', type=int, default=3)
    parser.add_argument('--max_length', type=int, default=128)
    parser.add_argument('--log_dir', type=str, default='./runs/food_model3_1')

    return parser.parse_args(argv)


def train_model(model, dataloader, criterion, optimizer, device, epochs, writer=None):
    model.train()
    for epoch in range(epochs):
        running_loss = 0.0
        progress_bar = tqdm(dataloader, desc=f'Epoch {epoch+1}/{epochs}', unit='batch')

        for input_ids, attention_mask, labels in progress_bar:
            input_ids, attention_mask, labels = input_ids.to(device), attention_mask.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(input_ids, attention_mask)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            progress_bar.set_postfix(loss=running_loss / (progress_bar.n + 1), refresh=True)
        epoch_loss = running_loss / len(dataloader)
        train_acc = evaluate_accuracy(model, dataloader, device)
        if writer is not None:
            writer.add_scalar('Loss/train', epoch_loss, epoch)
            writer.add_scalar('Accuracy/train', train_acc, epoch)
        print(f"Epoch {epoch+1} 结束, 平均 Loss: {running_loss / len(dataloader):.4f}")


def evaluate_accuracy(model, dataloader, device):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for input_ids, attention_mask, labels in dataloader:
            input_ids, attention_mask, labels = input_ids.to(device), attention_mask.to(device), labels.to(device)
            outputs = model(input_ids, attention_mask)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    return correct / max(1, total)


def predict_test(model, dataloader, le, test_ids, device, output_path='submission.csv', return_probabilities=False):
    model.eval()
    predictions = []
    prob_chunks = []

    with torch.no_grad():
        for input_ids, attention_mask in tqdm(dataloader, desc="Predicting", unit='batch'):
            input_ids, attention_mask = input_ids.to(device), attention_mask.to(device)
            outputs = model(input_ids, attention_mask)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs.data, 1)
            predictions.extend(predicted.cpu().numpy())
            if return_probabilities:
                prob_chunks.append(probs.cpu().numpy())

    predicted_cuisines = le.inverse_transform(predictions)

    submission_df = pd.DataFrame({
        'id': test_ids,
        'cuisine': predicted_cuisines
    })
    if output_path:
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        submission_df.to_csv(output_path, index=False)

    if return_probabilities:
        return np.vstack(prob_chunks) if prob_chunks else np.empty((0, len(le.classes_)))


def main(parsed_args=None, return_outputs=False):
    args = parsed_args or parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"device: {device}")

    data = create_cuisine_datasets(args.train_path, args.test_path, max_length=args.max_length)
    train_dataset = data['train_dataset']
    test_dataset = data['test_dataset']
    label_encoder = data['label_encoder']
    test_ids = data['test_ids']
    vocab_size = data['input_dim']
    num_classes = data['num_classes']

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    model = CuisineClassifier_Transformer(
        vocab_size=vocab_size,
        num_classes=num_classes,
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        max_length=args.max_length
    ).to(device)
    writer = SummaryWriter(log_dir=args.log_dir)
    if not args.do_train and args.load_model and os.path.exists(args.model_path):
        print(f"loading from {args.model_path}")
        model.load_state_dict(torch.load(args.model_path, map_location=device))
    else:
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
        train_model(model, train_loader, criterion, optimizer, device, args.epochs, writer)
        if args.model_path:
            os.makedirs(os.path.dirname(args.model_path) or '.', exist_ok=True)
            torch.save(model.state_dict(), args.model_path)
            print(f"model saved to {args.model_path}")

    train_acc = evaluate_accuracy(model, train_loader, device)
    print(f"train acc: {train_acc:.4f}")
    writer.add_scalar('Accuracy/train_final', train_acc, args.epochs)
    writer.close()

    probs = predict_test(
        model,
        test_loader,
        label_encoder,
        test_ids,
        device,
        args.output_path,
        return_probabilities=True
    )

    pred_indices = probs.argmax(axis=1)
    pred_labels = label_encoder.inverse_transform(pred_indices)
    pred_max_probs = probs[np.arange(len(pred_indices)), pred_indices]

    if return_outputs:
        return {
            'train_accuracy': train_acc,
            'train_size': len(train_dataset),
            'test_probabilities': pred_max_probs,
            'test_ids': np.array(test_ids),
            'predict_label': pred_labels,
            'label_encoder': label_encoder,
            'classes': np.array(label_encoder.classes_)
        }


if __name__ == '__main__':
    main()
