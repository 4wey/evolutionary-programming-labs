"""Предсказание сохранённой моделью для четырёх исходных признаков."""
import argparse,json
from pathlib import Path
import numpy as np
from main import predict
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('features',nargs=4,type=float);args=ap.parse_args();root=Path(__file__).resolve().parent/'results'
 hp=json.loads((root/'selected.json').read_text())['hyperparameters'];m=np.load(root/'selected_model.npz')
 x=(np.array(args.features)[None,:]-m['mean'])/m['std'];model=[m[k] for k in ['w1','b1','w2','b2']]
 print('Класс:',int(predict(model,x,hp['activation'])[0]))
