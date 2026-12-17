## Train the Spanish->English pragmatic feature mapping (MLP) on DRAL.
## Follows the Speech_Translation_Model_Tutorial notebook in
## github.com/mdekorte/Pragmatic_Similarity_Computation (Marcel de Korte).

import argparse
import os
import torch
import pragmatic_features as pf

args = argparse.ArgumentParser()
args.add_argument('--dral', type=str, required=True)  # path to DRAL16kHz/fragments-short
args.add_argument('-o', '--output', type=str, required=True)  # where to save the trained weights
parsed = args.parse_args()

here = os.path.dirname(os.path.abspath(__file__))

def read_list(name):
    with open(os.path.join(here, 'pragmatic_filelists', name)) as f:
        return [line.strip() for line in f if line.strip()]

es_train = read_list('train_filelist_es.txt')
en_train = read_list('train_filelist_en.txt')
es_test = read_list('test_filelist_es.txt')
en_test = read_list('test_filelist_en.txt')

assert [f[3:] for f in es_train] == [f[3:] for f in en_train], 'train lists are not paired'
assert [f[3:] for f in es_test] == [f[3:] for f in en_test], 'test lists are not paired'

device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = pf.load_model(device)

def features_for(filelist, english):
    feats = []
    for i, name in enumerate(filelist):
        f = pf.extract(model, os.path.join(parsed.dral, name), device)
        if english:
            f = pf.select_english(f)
        feats.append(f)
        if i % 500 == 0:
            print(f'{i}/{len(filelist)}')
    return torch.stack(feats)

X_train = features_for(es_train, english=False)
y_train = features_for(en_train, english=True)
X_test = features_for(es_test, english=False)
y_test = features_for(en_test, english=True)
print('train:', X_train.shape, y_train.shape, 'test:', X_test.shape, y_test.shape)

torch.manual_seed(42)
mlp = pf.build_mlp().to(device)
optimizer = torch.optim.Adam(mlp.parameters(), lr=0.001, weight_decay=0.0001)
loss_fn = torch.nn.MSELoss()
train_set = torch.utils.data.TensorDataset(X_train.to(device), y_train.to(device))
loader = torch.utils.data.DataLoader(train_set, batch_size=500, shuffle=True)

mlp.train()
for epoch in range(40):
    total = 0
    for batch_X, batch_y in loader:
        optimizer.zero_grad()
        loss = loss_fn(mlp(batch_X), batch_y)
        loss.backward()
        optimizer.step()
        total += loss.item()
    if epoch % 10 == 0:
        print(f'epoch {epoch + 1}/40, loss {total / len(loader):.4f}')

mlp.eval()
with torch.no_grad():
    y_pred = mlp(X_test.to(device)).cpu()
mae = torch.nn.functional.l1_loss(y_pred, y_test).item()
mse = torch.nn.functional.mse_loss(y_pred, y_test).item()
cos = torch.nn.functional.cosine_similarity(y_pred, y_test, dim=1).mean().item()
cos_wrong = torch.nn.functional.cosine_similarity(y_pred, y_test.roll(1, dims=0), dim=1).mean().item() ## cos.sim of mismatched pairs
print(f'test: MAE {mae:.4f}, MSE {mse:.4f}, cosine {cos:.4f}, wrong {cos_wrong:.4f}')

os.makedirs(os.path.dirname(parsed.output) or '.', exist_ok=True)
torch.save(mlp.cpu().state_dict(), parsed.output)
print('saved to', parsed.output)
