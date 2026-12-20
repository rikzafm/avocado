from groups import *
from PIL import Image,ImageDraw,ImageFont
pairs={}
for r in list(csv.reader(open(OUT/'matches.csv')))[1:]:
    i,j,flip,n,span=map(int,r)
    if dev[i] and dev[j] and y[i]!=y[j] and n>=25 and span>=100:
        key=tuple(sorted([i,j]))
        pairs[key]=max(pairs.get(key,0),n)
out=Image.new('RGB',(1240,1050),'#eff1f4')
d=ImageDraw.Draw(out)
font=ImageFont.truetype('arial.ttf',16)
with (OUT/'review.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['rank','matched_keypoints','first','first_label','second','second_label'])
    for k,((i,j),n) in enumerate(sorted(pairs.items(),key=lambda r:-r[1])):
        line=[k+1,n]
        for u,a in enumerate([i,j]):
            p,name,c=rows[a]
            line.extend([p+'/'+name,LABELS[c]])
            if k<15:
                x,y0=410*(k%3)+u*193+12,210*(k//3)+6
                out.paste(Image.open(DATA/p/name).resize((180,180)),(x,y0))
                d.text((x,y0+183),f'#{k+1}  {LABELS[c]}',font=font,fill='#213438')
        w.writerow(line)
out.save(OUT/'review.jpg',quality=92)
print(len(pairs))
