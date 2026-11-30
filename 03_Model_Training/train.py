from pathlib import Path
import time, csv, re, codecs
import torch
from torch import nn
import tiktoken

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent
ENC = 'o200k_base'
CONTEXT = 64

class Model(nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.emb = nn.Embedding(vocab, 64)
        self.pos = nn.Embedding(CONTEXT, 64)
        self.blocks = nn.TransformerEncoder(nn.TransformerEncoderLayer(64, 4, 128, dropout=0, batch_first=True, norm_first=True), 2, enable_nested_tensor=False)
        self.head = nn.Linear(64, vocab)
    def forward(self, x):
        n = x.size(1)
        mask = torch.ones(n,n,dtype=torch.bool,device=x.device).triu(1)
        return self.head(self.blocks(self.emb(x)+self.pos(torch.arange(n,device=x.device)), mask=mask))

@torch.no_grad()
def generate(model, prompt, vocab, enc, seed, stream=False, length=30):
    lookup = {v:i for i,v in enumerate(vocab)}
    ids = [lookup[t] for t in enc.encode(prompt)]
    rng = torch.Generator().manual_seed(seed)
    model.eval()
    decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
    pieces = []
    if stream: print(prompt,end='',flush=True)
    for _ in range(length):
        logits = model(torch.tensor([ids[-CONTEXT:]]))[0,-1]
        token = torch.multinomial(logits.softmax(-1),1,generator=rng).item()
        ids.append(token)
        piece = decoder.decode(enc.decode_single_token_bytes(vocab[token]))
        pieces.append(piece)
        if stream: print(piece,end='',flush=True)
    tail = decoder.decode(b'',final=True)
    if stream: print(tail,flush=True)
    return prompt+''.join(pieces)+tail

def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    torch.set_num_threads(2)
    torch.manual_seed(42)
    enc = tiktoken.get_encoding(ENC)
    corpus = (ROOT/'01_Training_Data/fineweb_corpus.txt').read_text(encoding='utf-8')
    tokens = enc.encode(corpus)
    path = ROOT/'02_Text_Representation/fineweb_tokens.txt'
    try:
        raw = path.read_text(encoding='utf-8').strip()
        supplied = [int(x) for x in re.split(r'[,\s]+',raw.strip('[]')) if x]
    except (OSError, ValueError): supplied = []
    if supplied != tokens:
        print('Token file mismatch: regenerating from corpus.')
        path.write_text(', '.join(map(str,tokens)),encoding='utf-8')
    else: print('Token file matches corpus exactly.')
    assert enc.decode(tokens)==corpus
    vocab = sorted(set(tokens)); lookup = {v:i for i,v in enumerate(vocab)}
    data = torch.tensor([lookup[t] for t in tokens])
    assert len(data)>CONTEXT+1, 'Corpus too short'
    model = Model(len(vocab)); opt = torch.optim.AdamW(model.parameters(),lr=0.002)
    prompt = next((p for p in ['The company','The','I'] if all(t in lookup for t in enc.encode(p))),enc.decode(tokens[:1]))
    if not prompt or not all(t in lookup for t in enc.encode(prompt)): raise ValueError('No valid training prompt')
    print('Characters:',len(corpus),'Tokens:',len(tokens),'Vocabulary:',len(vocab))
    rows=[]; samples=[]
    def sample(label):
        print('\n'+label)
        result=generate(model,prompt,vocab,enc,123,True)
        samples.append(label+'\n'+result)
        (OUT/'generated_samples.txt').write_text('\n\n'.join(samples),encoding='utf-8')
    sample('Before training')
    start=time.monotonic(); step=0
    with (OUT/'training_log.csv').open('w',newline='') as f:
        writer=csv.writer(f); writer.writerow(['step','loss','elapsed_seconds','tokens_per_second'])
        print('step | loss | elapsed time | tokens/second')
        while time.monotonic()-start<60:
            model.train(); step+=1
            ix=torch.randint(0,len(data)-CONTEXT,(4,))[:,None]+torch.arange(CONTEXT)
            x=data[ix]; y=data[ix+1]
            opt.zero_grad(); logits=model(x)
            loss=nn.functional.cross_entropy(logits.reshape(-1,len(vocab)),y.reshape(-1)); loss.backward(); opt.step()
            elapsed=time.monotonic()-start; row=(step,loss.item(),elapsed,step*4*CONTEXT/elapsed)
            rows.append(row); writer.writerow(row); f.flush()
            print(f'{step} | {row[1]:.4f} | {elapsed:.2f}s | {row[3]:.1f}',flush=True)
            if step%20==0: sample(f'After {step} updates')
    sample('After training')
    torch.save({'state':model.state_dict(),'vocab':vocab,'encoding':ENC},OUT/'model.pt')
    plt.plot([r[0] for r in rows],[r[1] for r in rows]); plt.xlabel('Update'); plt.ylabel('Training loss'); plt.tight_layout(); plt.savefig(OUT/'loss_plot.png'); plt.close()
    print('Saved results in',OUT)

if __name__=='__main__': main()
