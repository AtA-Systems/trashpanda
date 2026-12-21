# Rocky’s Workshop · Late lunch

![Rocky in a teal jacket types beside a steaming bowl of ramen. A wind bell hangs above sunlit rice fields outside the repair shop.](workshop.webp)

## Source and credits

Original illustration and icon drawn in code by the OpenAI coding assistant for TrashPanda, following §6 of `docs/roadmap/research-publication-plan.md`. No image model was available through the configured credentials. No stock art, imported characters, fonts, photos or external textures were used. The paint effect comes from layered SVG washes, irregular contours and seeded paper grain. The computer shows a decorative node sketch, not a result.

`logo.svg` is the editable portrait master. The source below builds the scene in memory and writes only `workshop.webp` (1800 × 1200). To rebuild, run the Python block in this directory with Python 3.13, CairoSVG 2.9.1, NumPy 2.5.5 and Pillow 13.0.0 with WebP support. Cairo and encoder versions can affect the final pixels.

**Release decision pending:** obtain the maintainers’ explicit artwork license and character/mark approval before publication. This note grants no separate license and makes no claim of exclusivity or public-domain status for the name Rocky.

## Character sheet

![Front view of Rocky](logo.svg)

- Front: broad diamond cheeks, rounded cream-rimmed ears, three uneven crown tufts, two tapered charcoal mask patches and a small triangular nose. Leave light fur between the lenses.
- Working pose: tip the head toward the monitor, shift both pupils together, and keep the smile small. The yellow pencil with a red eraser stays behind Rocky’s right ear (viewer’s left in front view).
- Costume: faded teal work jacket, rolled cuffs, brass fastener, ochre shirt. The curved tail has broad dark bands and a dark tip. For the small mark, retain the glasses, pencil and jacket collar; omit the tail and texture.
- Palette: rice paper `#FAF6E9`, ink `#293630`, teal `#39776D`, evening sky `#344E60`, tawny fur `#C38F62`, egg yellow `#FFBD46`, chili red `#C64D34`. Warm the window-facing edges and keep cool shadows under the sleeves.

## Scene source

```python
from random import Random
import math, io
import numpy as np
from PIL import Image
import cairosvg

rng=Random(37)
pick=rng.choice
r=rng.uniform
ink='392f30'
cream='fff1c9'
s=['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="800" stroke-linecap="round" stroke-linejoin="round">']
add=s.append
def color(c):return 'none' if not c else 'url(#'+c[1:]+')' if c.startswith('@') else '#'+c
def shape(tag,attrs,c,b=None,w=2,a=1):
    add(f'<{tag} {attrs} fill="{color(c)}" stroke="{color(b)}" stroke-width="{w}" opacity="{a}"/>')
def p(d,c=None,b=None,w=2,a=1):shape('path',f'd="M{d}"',c,b,w,a)
def l(d,b=ink,w=2,a=1):p(d,None,b,w,a)
def e(x,y,u,v,c,b=None,w=2,a=1):shape('ellipse',f'cx="{x}" cy="{y}" rx="{u}" ry="{v}"',c,b,w,a)
def box(x,y,u,v,c,b=None,w=2,k=0,a=1):shape('rect',f'x="{x}" y="{y}" width="{u}" height="{v}" rx="{k}"',c,b,w,a)
def g(x,y,t=0,z=1):add(f'<g transform="translate({x} {y}) rotate({t}) scale({z})">')
def end():add('</g>')
def grad(name,cs,x=0):
    add(f'<linearGradient id="{name}" x2="{x}" y2="1">')
    for i,c in enumerate(cs.split()):add(f'<stop offset="{i/(len(cs.split())-1)}" stop-color="#{c}"/>')
    add('</linearGradient>')
grad('sky','76b3bb ffdfa3 fff1ae ffb16c')
grad('fur','f6c27e b48867 735451',.4)
grad('bib','fff4d1 f1d7ad c6997c')
grad('coat','8eb399 39776d 21434a',.55)
grad('wood','915134 ce7540 7f4333')
grad('table','fac276 e09954 9e5334',.38)
grad('case','ffedbb d19960 805041',.7)
grad('red','f38b40 c34329 782928',.55)
grad('glass','447174 243945 182936')
add('<radialGradient id="haze"><stop stop-color="#fffbb0"/><stop offset="1" stop-color="#ffb857" stop-opacity="0"/></radialGradient>')
# Valley, clouds, terraced fields
box(0,0,1200,800,'@sky')
for x,y in [(66,137),(520,61),(230,215),(22,248),(735,158)]:
    for i in range(70):
        t=r(-1,1)
        e(x+t*170,y-r(0,50)*(1-abs(t)),r(8,55),r(2,19)*(1-abs(t))+.5,pick(['fff6d1','ffe6ba','ffefb1']),a=.46)
e(311,198,211,206,'@haze')
e(311,198,41,41,'fffbd5')
for j,c in enumerate(['c7947b','968481','567675','415f55']):
    pts=[]
    for x in range(-5,920,5):
        y=246+j*43+37*math.sin(x/99+j*2)+17*math.cos(x/46+j)+r(-4,4)
        pts.append(f'{x} {y}')
        if j>1:e(x,y,6,r(4,16),c)
    p(' '.join(pts)+'V490H-5Z',c)
    for i in range(130):
        x=r(0,820)
        e(x,r(328,430),r(3,43),r(1,5),'ffdb89',a=.13)
for i in range(8):
    y=378+i*16
    p(f'0 {y}q350 {-60+i*10} 820 3v96H0Z',pick(['bab749','edb746','89a052','e69840']),'716c40',3)
    for j in range(32):e(r(0,740),y+r(0,9),r(4,41),1,'ffef87',a=.61)
def house(x,y,z):
    g(x,y,0,z)
    box(0,0,115,47,'ffe09b','674636')
    for i in range(8):box(7+i*14,7,10,35,'66483b')
    p('-17 5L13 -27H93L133 6Z','354552','553c36')
    l('-13 0H124M10 -28H99','f5a95d',4)
    for i in range(11):l(f'{i*8+13} -24l{i*3-14} 23','70807a',2)
    end()
house(67,373,.78);house(237,362,.5);house(307,365,.35)
for x,y in [(190,353),(216,368),(44,369),(378,352)]:
    for j in range(47):
        h=r(0,82)
        e(x+r(-1,1)*h*.16,y-74+h,5,9,pick(['345455','4a6453','727846']))
for x,y,z in [(121,242,1),(341,306,.52)]:
    g(x,y,0,z)
    l('0 0v169M-27 12h54M-20 30h40','664338',5)
    for i in [-22,-9,13,22]:l(f'{i} 11v-8','4c4642',3)
    end()
for i in [0,13,19]:l(f'-20 {193+i}Q51 {248+i} 121 {245+i}Q242 {311+i} 341 {308+i*.55}Q411 322 481 316','564643',1.3)
# Workshop joinery
box(0,477,1200,145,'623931')
box(0,456,910,24,'@wood',ink)
box(0,455,910,6,'ffbc60')
for x in [0,388,756]:
    box(x,0,32,459,'@wood',ink,3)
    box(x+20,0,10,454,'492c2a')
    box(x,0,5,453,'ffb857')
    for i in range(19):e(x+r(6,19),r(0,444),r(.4,1.5),r(3,36),'552e29',a=.58)
box(0,-4,900,40,'@wood',ink)
box(0,38,900,8,'4a302b')
box(784,0,430,600,'4e3332')
for x in range(790,1210,55):box(x,0,52,600,'714338',ink,a=.63)
for y in [125,304,469]:
    for i in range(8):
        x=801+i*51
        h=r(42,105)
        if i%4==2:
            box(x,y-h,46,h,'64807a',ink,3,9)
            box(x,y-h,46,12,'c48149',ink)
            for j in range(28):e(x+r(5,41),y-r(3,h*.6),4,3,pick(['39393c','a87651','c69864']),ink,1)
            l(f'{x+6} {y-h+18}v22',cream,4,.68)
        else:
            box(x,y-h,46,h,pick(['9c5536','994739','30484b','ad784b']),ink,2,3)
            box(x+4,y-h+9,38,5,'f7bd72',a=.68)
            box(x+10,y-31,27,15,'deb578',ink)
            e(x+23,y-23,7,3,ink)
    box(782,y,440,22,'@wood',ink,3)
    box(783,y,440,5,'f29846')
    box(785,y+22,440,15,'2d2025',a=.65)
# Cascading leaves and wind bell
def leaf(x,y,t,z):
    g(x,y,t,z)
    p('0 0Q-23 -25 3 -51Q27 -24 0 0',pick(['43593d','798338','9ca638','355342','bdaa42']),'414730',1)
    p('0 0L3 -51Q16 -23 0 0','ffe052',a=.32)
    end()
for i in range(13):
    x=r(-15,219); h=r(20,228)*(1-x/280)
    l(f'{x} -5q-20 35 3 {h}','514b30',3)
    for j in range(10):leaf(x+r(-18,12),r(0,h),r(68,255),r(.42,1))
l('242 0V102M242 132V181','694630')
p('211 138Q212 95 242 96Q272 97 273 138Z','82aaa0','744635',2,.82)
e(242,138,31,6,'567174',ink)
e(242,141,6,7,'db6a37',ink)
l('220 123q1 -11 12 -17',cream,5)
p('236 166l19 -2q-3 41 19 72l-19 6q-22 -34 -19 -76','c24d2b','893626')
e(251,207,5,6,'f5b953')
for i in range(125):leaf(r(-15,68),r(411,528),r(-18,70),r(.4,1.6))
e(302,205,392,392,'@haze',a=.42)
# Ringed tail and work coat
l('430 586C211 612 276 414 167 445',ink,111)
l('430 586C211 612 276 414 167 445','967057',104)
p('187 389Q148 434 183 495Q98 511 116 432Q128 389 187 389','45393a')
p('230 397Q189 428 210 501L242 554Q240 486 301 465Q272 412 230 397','45393a')
l('133 412Q165 380 231 400','ffc877',4)
p('304 627Q295 434 436 385L632 383Q787 388 819 604Z','@coat',ink,5)
p('435 389L535 598L652 405Z','e8b871',ink,4)
p('455 398Q560 508 646 402L631 451Q535 530 455 398','a9472a',ink,3)
p('424 374L366 457L428 467L411 500L519 579Z','@coat',ink,4)
p('639 395L681 462L648 468L659 487L554 595Z','@coat',ink,4)
l('374 451l44 -63M420 496l9 -21M635 408l37 50','ffdc85',5,.7)
p('695 462Q756 473 794 529Q816 549 881 538L872 615Q717 589 690 568','@coat',ink,4)
# Rocky
g(560,291,7)
for x in [-134,134]:
    g(x,-103,24*x/134)
    p('-62 8C-69 -107 77 -120 60 17L45 62H-60Z','@bib',ink,5)
    p('-44 2C-46 -74 56 -84 43 13L28 43H-39Z','4a3936',ink,3)
    p('-32 4Q-12 -46 25 -34Q2 -23 9 6L-5 -2L-2 13Z','b7694d')
    end()
head='-186 19Q-168 -112 -61 -129L-78 -144L-19 -136Q-39 -156 -23 -153Q5 -150 30 -130Q154 -131 189 3L211 27L193 28L215 60L189 57Q124 138 3 144Q-114 147 -191 84L-217 82L-196 58L-220 55Z'
p(head,'@fur',ink,5)
l('-189 17Q-163 -105 -65 -127L-70 -138L-19 -132','ffdc87',7)
for i in range(230):
    x=r(-145,145);y=r(-122,-25)
    if (x/158)**2+(y/132)**2<.91:l(f'{x} {y}l{x*.055} {r(3,12)}',pick(['ffe09f','67463b']),r(.6,3),.21)
p('-214 53Q-141 26 -125 -4Q-73 -77 4 -33Q24 -21 40 -36Q129 -97 178 -6L209 52L186 53Q136 131 9 141Q-111 143 -187 80L-211 80L-191 58Z','@bib')
p('-200 28Q-155 24 -122 -10Q-62 -64 2 4Q10 74 -49 83Q-118 91 -185 47L-160 48Z','403637')
p('53 0Q105 -67 157 -18Q173 1 201 20L181 22L194 34Q123 95 76 64Q46 46 53 0','403637')
p('-112 -43Q-76 -82 -31 -51Q-65 -58 -112 -43M78 -53Q110 -85 144 -50Q113 -63 78 -53','fff0bb')
# Pencil tucked along the near temple
g(-178,14,-32)
box(-9,-143,18,168,'f3a62e',ink,3,3)
box(-7,-119,5,134,'ffe579')
box(-9,-154,18,20,'e66644',ink,3,4)
box(-10,-138,20,17,'b3ae93',ink,2)
l('-8 -132h16M-8 -127h16','675243',1)
end()
l('-191 13L-139 18M-6 14Q17 -2 45 10M167 9L186 2',ink,9)
for x in [-70,106]:
    y=19 if x<0 else 12
    rad=64 if x<0 else 58
    e(x,y,rad,rad,'47707a',a=.26)
    e(x+12,y+2,22,29,'241f23')
    e(x+16,y+15,14,11,'8b512e')
    e(x+11,y+1,14,19,'221e22')
    e(x+19,y-10,6,7,'fffdf1')
    e(x+5,y+10,3,3,'ffdc97')
    e(x,y,rad,rad,None,'30272a',11)
    e(x,y,rad,rad,None,'cc9247',4)
    l(f'{x-rad+6} {y-23}q13 -32 48 -39','fff2be',4)
    l(f'{x-39} {y-10}l19 -26M{x-37} {y+4}l10 -13','fff4ca',6,.42)
    for j in range(4):l(f'{x-25+j*11} {y+66}l-6 8','c16b49',3,.7)
p('-48 106Q-53 67 17 56Q73 44 94 89Q107 127 36 137Q-27 142 -48 106','fff0c9')
l('27 85v12q18 15 36 -6M27 97q-16 17 -36 2',ink,4)
p('-2 69C0 54 53 48 54 66Q52 82 27 89Q4 84 -2 69','30272b',ink,3)
e(15,65,10,4,'a9846c')
for x,y in [(-29,87),(-18,79),(-16,92),(68,78),(76,86)]:e(x,y,2,2,'9a694e')
end()
# Bench
box(0,590,1200,230,'@table',ink,4)
for y in [646,724,794]:
    l(f'0 {y}l1200 14','67372b',4)
    l(f'0 {y+3}l1200 14','ffc478',2)
for i in range(520):
    x=r(-50,1200);y=r(595,800)
    e(x,y,r(2,89),r(.3,1.7),pick(['773529','ffe79e']),a=r(.06,.26))
p('0 593H448L752 800H273Z','ffdc79',a=.43)
# Desktop terminal
e(981,638,276,48,'572f28',a=.6)
p('909 530L1080 520L1123 624L863 620Z','786050',ink,5)
p('803 258L1005 225Q1027 220 1047 232L1210 281V568L1088 599L805 565Z','@case',ink,5)
p('1045 232L1210 281V568L1088 599Z','825245',ink,4)
for i in range(11):l(f'{1100+i*10} {291+i*2}l5 63','463237',5)
p('787 275Q785 255 807 251L1021 226Q1051 222 1054 249L1089 573Q1092 605 1062 602L824 578Q805 577 804 556Z','@case',ink,5)
p('811 293Q811 280 827 278L1014 260Q1030 260 1033 279L1055 490Q1057 514 1039 513L842 507Q826 506 825 492Z','785448',ink,3)
p('823 305Q823 288 843 286L1002 272Q1023 271 1024 292L1043 475Q1043 495 1028 496L856 493Q835 492 835 474Z','@glass',ink,4)
for i in range(40):l(f'{831+i*.34} {304+i*4.6}l{186+i*.42} {-13+i*.34}','a6f5ce',.9,.11)
p('825 308Q826 292 846 289L966 278L834 408Z','e6fff5',a=.08)
nodes=[(861,352),(865,407),(869,453),(920,322),(926,385),(932,442),(991,339),(1001,413)]
for i,j in [(0,3),(0,4),(1,4),(2,4),(2,5),(3,6),(4,6),(4,7),(5,7)]:
    x,y=nodes[i];u,v=nodes[j]
    l(f'{x} {y}L{u} {v}','7cd4ac',2.6)
for i,(x,y) in enumerate(nodes):
    e(x,y,10,10,'ffcd68' if i in [4,7] else '91edc3','254249')
    e(x,y,4,4,'fff8c2')
for i in range(7):l(f'{836+i*8} {532+i*.6}l2 20','603f36',4)
box(963,539,88,10,ink,k=4)
e(1038,569,8,8,'caff73',ink)
e(1038,569,20,20,'@haze',a=.56)
# Keyboard, cable, rolled sleeve and paw
l('857 610C871 555 721 558 739 615',ink,8)
g(605,595,4)
p('0 0H300L378 72V84H-60V68Z','93664a',ink,4)
p('0 0H300L378 70H-60Z','f4cf89',ink,3)
for j in range(4):
    for i in range(14):
        x=4+i*(20.2+j*2)-j*13;y=5+j*15
        box(x,y,18+j*2,12,'734939',ink,1,2)
        box(x,y,17+j*2,8,'ffe6a8' if i!=13 else 'd06337',ink,1,2)
end()
e(515,633,202,30,'683929',a=.49)
p('365 456C298 470 290 594 333 626Q386 662 545 627L536 526Q450 545 415 532Q435 502 420 481','@coat',ink,5)
p('321 569Q341 611 449 589L413 577L493 581L508 627Q321 670 321 569','244950')
l('318 549Q331 477 368 469M420 536Q393 540 379 559','bad092',6)
p('515 559Q562 566 596 555Q636 547 681 591Q696 612 669 614Q666 635 640 626Q628 642 607 626L538 621Z','53423d',ink,4)
l('669 613q-5 -16 -24 -23M640 625q-2 -16 -21 -24',ink,4)
p('478 535Q536 504 556 538Q570 594 552 634Q532 649 486 636Q507 580 478 535','649888',ink,4)
l('488 539Q514 582 494 632','d6c382',3)
e(533,617,7,7,'e5a354',ink)
# Ramen
g(238,573)
e(31,125,177,28,'5e3027',a=.65)
box(-64,105,128,27,'8d3528',ink,4,10)
p('-144 0Q-126 123 0 123Q127 123 144 0Z','@red',ink,5)
p('-139 15Q0 83 139 15L131 40Q0 100 -132 40Z','fff0bc')
l('-127 50Q0 110 126 50','fcb953',4)
for i in range(13):
    x=i*19-114
    g(x,54-x*x*.0016,-x*.18)
    l('-7 0v-7h12v9h-6','c04726',3)
    end()
e(0,0,146,43,'ffeab2',ink,4)
e(0,3,134,35,'ac4823')
for i in range(40):
    x=r(-115,94);y=r(-21,28)*(1-(x/115)**2)**.5
    l(f'{x} {y}q8 -8 16 0t16 0','ffbc42',3)
for i in range(2):
    g(18+i*37,-17,-16+i*29)
    box(-20,-53,43,60,'293e36',ink)
    for j in range(39):e(r(-18,19),r(-50,1),1,3,'76904c',a=.43)
    end()
for i in [0,1]:
    g(-74+48*i,-8+i*11,-23+i*36)
    e(0,0,34,24,'fff4cc','954927',2)
    e(2,2,18,15,'ff9d12','ee7421')
    e(-4,-3,7,3,'ffdd58')
    end()
for i in range(40):
    e(r(11,94),r(-15,18),6,3,'cdd83e',pick(['417637','829338']),3)
for y in [0,19]:
    l(f'{-39+y*.25} 16L{-193+y} {-103-y}',ink,9)
    l(f'{-39+y*.25} 16L{-193+y} {-103-y}','ce7435',5)
    l(f'{-193+y} {-103-y}l23 19','952621',6)
for x,y,z in [(-58,-51,.85),(9,-81,1.1),(68,-84,.62)]:
    g(x,y,0,z)
    p('0 0C22 -49 -51 -49 -16 -109Q0 -133 -12 -156C31 -121 -24 -90 4 -62Q33 -32 0 0','fff8d2',a=.64)
    end()
end()
# Salvage: circuit board, screws, driver, tin
g(851,715,10)
box(-110,0,220,111,'317264',ink,4,5)
for i in range(24):
    x=r(-95,90);y=r(8,75)
    l(f'{x} {y}h12l7 7v19','97ad62',2)
    e(x,y,2,2,'ffc45b')
for x in [-72,-5,54]:
    for i in range(7):l(f'{x+i*5} 17v44','efc78e',3)
    box(x-4,25,39,28,'2a3334',ink)
    e(x+3,31,2,2,'b19173')
end()
for x,y in [(651,735),(695,714),(705,763),(415,706),(463,689)]:
    g(x,y,r(-60,60))
    box(0,-4,27,8,'ab9981',ink)
    for j in range(5):l(f'{6+j*4} -4l3 8',ink,1)
    e(0,0,8,11,'d1b68d',ink)
    l('-3 -5l6 10',ink,3)
    end()
g(393,779,-13)
box(0,-5,209,10,'c3b8a1',ink)
box(122,-16,113,32,'@red',ink,3,12)
l('136 -8h80','ffac49',4)
end()
g(1129,558)
for i in range(11):
    g(0,40,r(-25,27))
    h=r(129,245)
    box(-6,-h,12,h,'bcb195',ink)
    box(-13,-h-26,26,77,pick(['b74828','e7a33f','315152']),ink,3,10)
    l(f'-6 {-h-16}v46','ffeab4',3,.5)
    end()
box(-59,0,118,160,'@coat',ink,4,12)
for y in [8,19,132,144]:l(f'-58 {y}q57 9 116 0','d5a66b',5)
end()
for i in range(127):
    e(r(0,812),r(0,610),r(.5,2.6),r(.6,2.6),'fff7a4',a=r(.18,.91))
e(276,164,310,336,'@haze',a=.19)
p('0 137L0 213L480 607L614 598Z','ffdc70',a=.065)
add('</svg>')
svg=''.join(s)
# Broken edges and paper tooth, in three spatial scales
W,H=1800,1200
im=Image.open(io.BytesIO(cairosvg.svg2png(bytestring=svg.encode(),output_width=W*2,output_height=H*2))).convert('RGB').resize((W,H),Image.Resampling.LANCZOS)
rand=np.random.default_rng(57)
def noise(scale):
    field=rand.standard_normal((H//scale,W//scale)).astype('float32')
    return np.array(Image.fromarray(field).resize((W,H),Image.Resampling.BICUBIC))
y,x=np.indices((H,W))
def warp(q,n):
    return np.clip(np.rint(q+.52*noise(6)+.26*noise(2)+.62*noise(22)),0,n-1).astype(int)
a=np.array(im)[warp(y,H),warp(x,W)].astype('float32')
grain=5*noise(1)+3*noise(4)+3*noise(12)+3*noise(48)
a+=grain[:,:,None]
Image.fromarray(np.clip(a,0,255).astype('uint8')).save('workshop.webp',quality=85,method=6)
```
