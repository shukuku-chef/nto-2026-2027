"""Common Russian number phrases and amounts such as '2 млн 400 тыс.'."""
import re

values={
    'ноль':0,'один':1,'одна':1,'одно':1,'одного':1,'одной':1,
    'два':2,'две':2,'двух':2,'три':3,'трех':3,'четыре':4,'четырех':4,
    'пять':5,'пяти':5,'шесть':6,'шести':6,'семь':7,'семи':7,
    'восемь':8,'восьми':8,'девять':9,'девяти':9,'десять':10,'десяти':10,
    'одиннадцать':11,'двенадцать':12,'тринадцать':13,'четырнадцать':14,
    'пятнадцать':15,'шестнадцать':16,'семнадцать':17,'восемнадцать':18,'девятнадцать':19,
    'двадцать':20,'тридцать':30,'сорок':40,'пятьдесят':50,'шестьдесят':60,
    'семьдесят':70,'восемьдесят':80,'девяносто':90,'сто':100,'двести':200,
    'триста':300,'четыреста':400,'пятьсот':500,'шестьсот':600,'семьсот':700,
    'восемьсот':800,'девятьсот':900,'полтора':1.5,'полторы':1.5,'полутора':1.5,
    'пара':2,'пару':2,'пары':2,'десяток':10,'дюжину':12,'сотню':100
}
phrase=re.compile(r'\b(?:'+'|'.join(values)+r')\b')
amount=re.compile(r'(?<!\d)(\d+(?:[.,]\d+)?)\s*(миллиард\w*|млрд|миллион\w*|млн|тыс\w*\.?)\s+(\d+(?:[.,]\d+)?)\s*(тыс\w*\.?|млн|миллион\w*)?',re.I)
def multiplier(s):
    if not s:return 1
    if s.startswith(('миллиард','млрд')):return 1e9
    if s.startswith(('миллион','млн')):return 1e6
    return 1000

def mentions(text):
    previous_end=-10
    previous=-1
    for m in phrase.finditer(text):
        n=values[m[0]]
        if text[previous_end:m.start()]==' ' and previous>=20 and int(n)<previous and not(previous<100 and n>=10):
            total+=n
        else:
            start=m.start()
            total=n
        yield total,start,m.end()
        previous_end=m.end()
        previous=n
    for m in amount.finditer(text):
        if multiplier(m[2])<=multiplier(m[4]):continue
        a,b=float(m[1].replace(',','.')),float(m[3].replace(',','.'))
        yield a*multiplier(m[2])+b*multiplier(m[4]),m.start(),m.end()
