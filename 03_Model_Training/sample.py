import argparse, re
from train import ROOT, OUT, Model, generate, torch, tiktoken

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('mode',choices=['sky','corpus']); args=parser.parse_args()
    torch.set_num_threads(2)
    ck=torch.load(OUT/'model.pt',map_location='cpu',weights_only=True)
    vocab=ck['vocab']; allowed=set(vocab); enc=tiktoken.get_encoding(ck['encoding'])
    model=Model(len(vocab)); model.load_state_dict(ck['state'])
    def valid(p): return bool(p) and all(t in allowed for t in enc.encode(p))
    path=OUT/(args.mode+'_completions.txt')
    if args.mode=='sky':
        prompt='The sky is'; header='Beginning: '+prompt
        if not valid(prompt):
            msg='Cannot generate: missing token IDs '+str([t for t in enc.encode(prompt) if t not in allowed]); path.write_text(header+'\n'+msg,encoding='utf-8'); print(msg); return
    else:
        corpus=(ROOT/'01_Training_Data/fineweb_corpus.txt').read_text(encoding='utf-8')
        candidates=[]
        for m in re.finditer(r'[^.!?]+[.!?]',corpus):
            sentence=m.group().strip(); words=sentence.split()
            if 4<=len(words)<=20:
                p=' '.join(words[:3])
                if sentence.startswith(p) and valid(p): candidates.append((sentence,p))
        if not candidates: raise ValueError('No suitable corpus sentence found')
        sentence,prompt=max(candidates,key=lambda pair:corpus.count(pair[1]))
        header='Original sentence: '+sentence+'\nBeginning: '+prompt
    with path.open('w',encoding='utf-8') as f:
        f.write(header+'\n\n')
        for i in range(100):
            result=generate(model,prompt,vocab,enc,1000+i)
            print(f'{i+1}: {result}',flush=True); f.write(f'{i+1}: {result}\n'); f.flush()
    print('Saved',path)
if __name__=='__main__': main()
