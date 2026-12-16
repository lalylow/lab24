import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, confusion_matrix

df = pd.read_csv('reviews.csv')
print(df.head(3))
print('Классы:', df['label'].value_counts().to_dict())
print('Слова:', df['text'].iloc[0].lower().split())

X_train, X_test, y_train, y_test = train_test_split(
    df['text'], df['label'], test_size=0.25,
    stratify=df['label'], random_state=42)



pipe = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)),
                     LogisticRegression(max_iter=1000, random_state=42))
pipe.fit(X_train, y_train)
pred = pipe.predict(X_test)
print('Accuracy:', round(accuracy_score(y_test, pred), 3))
print('Матрица:', confusion_matrix(y_test, pred, labels=[0, 1]))
vec = pipe.named_steps['tfidfvectorizer']
print('Словарь:', len(vec.get_feature_names_out()))
print('Форма:', vec.transform(X_test).shape)


examples = ['отличная игра', 'плохая игра',
            'не плохая игра', 'ну просто гениально зависает']
for text, label, probs in zip(examples, pipe.predict(examples),
                              pipe.predict_proba(examples)):
    print(text, '->', label, 'p(1)=', round(probs[1], 3))
    
    
    
    my_examples = [
    'великолепная графика и сюжет, играю с удовольствием',   # позитив
    'ужасный баг, игра вылетает каждые пять минут',          # негатив
    'ну конечно, опять идеальный релиз без единой ошибки',   # сарказм
]
for text, label, probs in zip(my_examples, pipe.predict(my_examples),
                              pipe.predict_proba(my_examples)):
    print(text, '->', label, 'p(1)=', round(probs[1], 3))
    
    
    X_tr2, X_val, y_tr2, y_val = train_test_split(
    X_train, y_train, test_size=0.25,
    stratify=y_train, random_state=42)

for ngr in [(1, 1), (1, 2)]:
    p2 = make_pipeline(TfidfVectorizer(ngram_range=ngr),
                       LogisticRegression(max_iter=1000, random_state=42))
    p2.fit(X_tr2, y_tr2)
    val_acc = accuracy_score(y_val, p2.predict(X_val))
    pr = p2.predict(['не плохая игра'])[0]
    print(f'ngram={ngr}: val_acc={val_acc:.3f}, "не плохая игра" -> {pr}')
    
    
    
    print('nnz:', vec.transform(['квазипиксель']).nnz)
print('predict:', pipe.predict(['квазипиксель'])[0])


border = ['неплохо, но могло быть и лучше']
print(border[0], '->', pipe.predict(border)[0],
      'p(1)=', round(pipe.predict_proba(border)[0][1], 3))