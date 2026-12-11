import numpy as np ,math ,sys ,json ,os
from PIL import Image ,ImageDraw ,ImageFilter
OUT =sys .argv [1 ]if len (sys .argv )>1 else "out"
os .makedirs (OUT ,exist_ok =True )
SS =4
R =np .random .default_rng
class Cv :
    def __init__ (s ,w ,h ):
        s .w ,s .h =w ,h ;s .W ,s .H =w *SS ,h *SS
        s .rgb =np .zeros ((s .H ,s .W ,3 ),np .float32 );s .a =np .zeros ((s .H ,s .W ),np .float32 )
        Y ,X =np .mgrid [0 :s .H ,0 :s .W ].astype (np .float32 )
        s .X ,s .Y =(X +.5 )/SS ,(Y +.5 )/SS
    def over (s ,col ,a ):
        a =np .clip (a ,0 ,1 );col =np .asarray (col ,np .float32 )
        if col .ndim ==1 :col =col [None ,None ]
        s .rgb =col *a [...,None ]+s .rgb *(1 -a [...,None ]);s .a =a +s .a *(1 -a )
    def add (s ,col ,a ,k =.8 ):
        a =np .clip (a ,0 ,1 );col =np .asarray (col ,np .float32 )
        if col .ndim ==1 :col =col [None ,None ]
        s .rgb =s .rgb +col *a [...,None ];s .a =np .clip (s .a +a *k ,0 ,1 )
        s .rgb =np .minimum (s .rgb ,255 *s .a [...,None ]+1e-3 )
    def mask (s ,fn ,blur =0 ):
        im =Image .new ('L',(s .W ,s .H ),0 );d =ImageDraw .Draw (im )
        fn (d ,lambda *p :[v *SS for v in p ])
        if blur :im =im .filter (ImageFilter .GaussianBlur (blur *SS ))
        return np .asarray (im ,np .float32 )/255
    def image (s ):
        a =np .clip (s .a ,0 ,1 )
        pm =[np .clip (s .rgb [...,c ],0 ,255 ).astype (np .float32 )for c in range (3 )]+[(a *255 ).astype (np .float32 )]
        ch =[np .asarray (Image .fromarray (x ,'F').resize ((s .w ,s .h ),Image .LANCZOS ))for x in pm ]
        al =np .clip (ch [3 ],0 ,255 )
        arr =np .dstack ([np .where (al >.5 ,c *255 /np .maximum (al ,1e-3 ),0 )for c in ch [:3 ]]+[al ])
        return Image .fromarray (np .clip (arr ,0 ,255 ).astype (np .uint8 ),'RGBA')
def blurA (a ,r ):
    return np .asarray (Image .fromarray ((np .clip (a ,0 ,1 )*255 ).astype (np .uint8 )).filter (ImageFilter .GaussianBlur (r *SS )),np .float32 )/255
_g ={}
def vn (u ,v ,f ,seed ):
    k =(f ,seed )
    if k not in _g :_g [k ]=R (seed ).random ((f +2 ,f +2 )).astype (np .float32 )
    G =_g [k ];x =np .mod (u *f ,f );y =np .mod (v *f ,f )
    x0 =np .floor (x ).astype (int );y0 =np .floor (y ).astype (int );fx =x -x0 ;fy =y -y0
    fx =fx *fx *(3 -2 *fx );fy =fy *fy *(3 -2 *fy );x1 =(x0 +1 )%f ;y1 =(y0 +1 )%f
    return (G [y0 ,x0 ]*(1 -fx )+G [y0 ,x1 ]*fx )*(1 -fy )+(G [y1 ,x0 ]*(1 -fx )+G [y1 ,x1 ]*fx )*fy
def fbm (u ,v ,f ,seed ,o =4 ):
    s ,a ,t =0 ,1 ,0
    for i in range (o ):s =s +a *vn (u ,v ,f *2 **i ,seed +i );t +=a ;a *=.5
    return s /t
def mix (a ,b ,t ):
    t =np .clip (t ,0 ,1 )[...,None ];return np .asarray (a ,np .float32 )*(1 -t )+np .asarray (b ,np .float32 )*t
def ease (q ,p =2.2 ):return 1 -(1 -q )**p
def gs (x ,w ):return np .exp (-(x /w )**2 )
def mat (c ,m ,dark ,light ,bev =3 ,spec =.6 ,nz =None ,rough =.25 ,lit =(-.55 ,-.83 )):
    h =blurA (m ,bev );gy ,gx =np .gradient (h *SS *bev )
    nl =np .clip (-(gx *lit [0 ]+gy *lit [1 ]),-1 ,1 )
    t =.45 +.55 *nl +(0 if nz is None else (nz -.5 )*rough *2 )
    col =mix (dark ,light ,t )
    sp =np .clip (nl -.55 ,0 ,1 )*2.2 *spec
    col =col +sp [...,None ]*255 *.6
    c .over (np .clip (col ,0 ,255 ),m )
def glow (c ,m ,col ,r ,k =1. ):
    c .add (col ,blurA (m ,r )*k )
IC =192
def poly (pts ):return lambda d ,S :d .polygon (S (*[v for p in pts for v in p ]),fill =255 )
def lineM (pts ,w ):return lambda d ,S :d .line (S (*[v for p in pts for v in p ]),fill =255 ,width =int (w *SS ),joint ='curve')
def ell (x0 ,y0 ,x1 ,y1 ):return lambda d ,S :d .ellipse (S (x0 ,y0 ,x1 ,y1 ),fill =255 )
def rot (pts ,cx ,cy ,a ):
    ca ,sa =math .cos (a ),math .sin (a )
    return [(cx +(x -cx )*ca -(y -cy )*sa ,cy +(x -cx )*sa +(y -cy )*ca )for x ,y in pts ]
def save_sheet (frames ,name ,q =70 ):
    w ,h =frames [0 ].size
    sh =Image .new ('RGBA',(w *len (frames ),h ))
    for i ,f in enumerate (frames ):sh .paste (f ,(i *w ,0 ))
    sh .save (f'{OUT }/{name }.png');sh .save (f'{OUT }/{name }.webp','WEBP',quality =q ,alpha_quality =70 ,method =6 )
    return sh
def hx (s ):return np .array ([int (s [i :i +2 ],16 )for i in (1 ,3 ,5 )],np .float32 )
TAU =math .pi *2
def P_ (cx ,cy ,ang ,L ):
    return lambda pts :rot ([(cx +x *L ,cy +y *L )for x ,y in pts ],cx ,cy ,ang )
def jian (c ,cx ,cy ,ang ,L =1. ,glowk =1. ,tassel =0. ):
    P =P_ (cx ,cy ,ang ,L )
    nz =fbm (c .X /40 ,c .Y /40 ,4 ,41 )
    bl =c .mask (poly (P ([(-6 ,-6 ),(100 ,-5 ),(122 ,0 ),(100 ,5 ),(-6 ,6 )])))
    glow (c ,bl ,(90 ,190 ,255 ),5 *L ,.7 *glowk )
    mat (c ,bl ,(70 ,96 ,120 ),(235 ,246 ,255 ),1.6 ,1. ,nz ,.15 )
    rd =c .mask (lineM (P ([(-4 ,0 ),(104 ,0 )]),max (1 ,1.1 *L )))
    c .over ((255 ,255 ,255 ),rd *.75 )
    gd =c .mask (poly (P ([(-12 ,-14 ),(-4 ,-10 ),(-1 ,0 ),(-4 ,10 ),(-12 ,14 ),(-9 ,0 )])))
    mat (c ,gd ,(80 ,52 ,14 ),(240 ,204 ,120 ),1.4 ,.9 )
    gp =c .mask (poly (P ([(-46 ,-3.6 ),(-12 ,-3.6 ),(-12 ,3.6 ),(-46 ,3.6 )])))
    mat (c ,gp ,(16 ,22 ,40 ),(70 ,90 ,140 ),1.2 ,.3 )
    for i in range (5 ):
        x =-42 +i *6.6
        c .over ((140 ,160 ,210 ),c .mask (lineM (P ([(x ,-3.4 ),(x +3 ,3.4 )]),max (1 ,.9 *L )))*.7 )
    pm =c .mask (poly (P ([(-56 ,0 ),(-50 ,-6 ),(-45 ,0 ),(-50 ,6 )])))
    mat (c ,pm ,(80 ,52 ,14 ),(240 ,204 ,120 ),1.2 ,.9 )
    if tassel :
        (px ,py ),=P ([(-54 ,0 )])
        pts =[(px ,py )]
        for k in range (1 ,6 ):
            pts .append ((px -k *5 *L *math .cos (ang )+math .sin (k *.9 +tassel )*3 *L ,py -k *5 *L *math .sin (ang )+k *3.2 *L ))
        c .over ((200 ,30 ,30 ),c .mask (lineM (pts ,2.6 *L )))
    return bl
def coin (c ,x ,y ,r ,a =0. ):
    m =c .mask (ell (x -r ,y -r ,x +r ,y +r ))
    h =r *.32 ;sq =rot ([(x -h ,y -h ),(x +h ,y -h ),(x +h ,y +h ),(x -h ,y +h )],x ,y ,a )
    hole =c .mask (poly (sq ))
    m =np .clip (m -hole ,0 ,1 )
    mat (c ,m ,(86 ,58 ,16 ),(238 ,200 ,110 ),max (.8 ,r *.14 ),.9 ,fbm (c .X /20 ,c .Y /20 ,4 ,61 ),.3 )
    rim =c .mask (ell (x -r *.78 ,y -r *.78 ,x +r *.78 ,y +r *.78 ))
    c .over ((120 ,84 ,26 ),np .clip (rim -c .mask (ell (x -r *.7 ,y -r *.7 ,x +r *.7 ,y +r *.7 )),0 ,1 )*.5 )
    for k in range (4 ):
        aa =a +k *math .pi /2 ;px ,py =x +math .cos (aa )*r *.55 ,y +math .sin (aa )*r *.55
        s =r *.1
        c .over ((110 ,76 ,20 ),c .mask (poly (rot ([(px -s ,py -s *.6 ),(px +s ,py -s *.6 ),(px +s ,py +s *.6 ),(px -s ,py +s *.6 )],px ,py ,aa )))*.8 )
def coinsword (c ,cx ,cy ,ang ,L =1. ,tassel =0. ,glowk =1. ):
    P =P_ (cx ,cy ,ang ,L )
    c .over ((170 ,20 ,20 ),c .mask (lineM (P ([(-50 ,0 ),(112 ,0 )]),2.4 *L )))
    n =7
    for i in range (n ):
        x =-2 +i *16.2 ;r =(9.6 -i *.5 )*L
        (px ,py ),=P ([(x ,0 )])
        coin (c ,px ,py ,r ,ang +i *.3 )
    (tx ,ty ),=P ([(118 ,0 )])
    tip =c .mask (poly (P ([(106 ,-4 ),(124 ,0 ),(106 ,4 )])))
    mat (c ,tip ,(86 ,58 ,16 ),(238 ,200 ,110 ),1 ,.9 )
    gd =c .mask (poly (P ([(-16 ,-13 ),(-8 ,-9 ),(-6 ,0 ),(-8 ,9 ),(-16 ,13 ),(-12 ,0 )])))
    mat (c ,gd ,(86 ,58 ,16 ),(238 ,200 ,110 ),1.3 ,.9 )
    gp =c .mask (poly (P ([(-46 ,-3.6 ),(-16 ,-3.6 ),(-16 ,3.6 ),(-46 ,3.6 )])))
    mat (c ,gp ,(110 ,16 ,16 ),(230 ,70 ,60 ),1.2 ,.4 )
    for i in range (4 ):
        x =-42 +i *7
        c .over ((80 ,8 ,8 ),c .mask (lineM (P ([(x ,-3.4 ),(x +3.4 ,3.4 )]),max (1 ,.9 *L )))*.7 )
    (px ,py ),=P ([(-48 ,0 )])
    pts =[(px ,py )]
    for k in range (1 ,6 ):
        pts .append ((px -k *4.6 *L *math .cos (ang )+math .sin (k *.9 +tassel )*3 *L ,py -k *4.6 *L *math .sin (ang )+k *3.4 *L ))
    c .over ((210 ,30 ,30 ),c .mask (lineM (pts ,3 *L )))
    kn =c .mask (ell (px -3.2 *L ,py -3.2 *L ,px +3.2 *L ,py +3.2 *L ))
    c .over ((240 ,60 ,40 ),kn )
def needle (c ,x0 ,y0 ,ang ,L ,glowk =1. ):
    P =P_ (x0 ,y0 ,ang ,L )
    m =c .mask (poly (P ([(-40 ,-2.1 ),(34 ,-1.3 ),(46 ,0 ),(34 ,1.3 ),(-40 ,2.1 )])))
    eye =c .mask (ell (*P ([(-36 ,-.7 )])[0 ],*P ([(-31 ,.7 )])[0 ]))if False else c .mask (poly (P ([(-37 ,-.5 ),(-31 ,-.4 ),(-31 ,.4 ),(-37 ,.5 )])))
    glow (c ,m ,(140 ,200 ,255 ),3 *L ,.8 *glowk )
    mat (c ,np .clip (m -eye ,0 ,1 ),(90 ,104 ,130 ),(250 ,252 ,255 ),1 ,1. )
    return m
def icon_box ():
    c =Cv (IC ,IC )
    glow (c ,c .mask (ell (36 ,30 ,156 ,150 ),22 ),(40 ,130 ,230 ),8 ,.45 )
    nz =fbm (c .X /36 ,c .Y /36 ,4 ,71 )
    lid =c .mask (poly ([(42 ,100 ),(150 ,100 ),(168 ,56 ),(60 ,50 )]))
    mat (c ,lid *.9 ,(30 ,14 ,10 ),(120 ,60 ,36 ),2 ,.3 ,nz ,.25 )
    for i ,a in enumerate ([-2.12 ,-1.78 ,-1.36 ,-1.02 ]):
        jian (c ,96 +(i -1.5 )*12 ,116 -abs (i -1.5 )*4 ,a ,.62 ,1. )
    body =c .mask (poly ([(42 ,108 ),(150 ,108 ),(142 ,168 ),(50 ,168 )]))
    mat (c ,body ,(40 ,18 ,12 ),(150 ,74 ,44 ),2.4 ,.4 ,nz ,.25 )
    grain =body *np .clip (fbm (c .X /90 ,c .Y /12 ,4 ,72 )*2 -.8 ,0 ,1 )
    c .over ((30 ,12 ,8 ),grain *.5 )
    top =c .mask (poly ([(36 ,100 ),(156 ,100 ),(150 ,110 ),(42 ,110 )]))
    mat (c ,top ,(60 ,30 ,18 ),(190 ,110 ,60 ),1.4 ,.5 )
    for (x ,y )in [(46 ,112 ),(138 ,112 ),(52 ,156 ),(132 ,156 )]:
        m =c .mask (poly ([(x ,y ),(x +10 ,y ),(x +10 ,y +8 ),(x ,y +8 )]))
        mat (c ,m ,(86 ,58 ,16 ),(238 ,200 ,110 ),1 ,.9 )
    seal =c .mask (ell (84 ,122 ,108 ,146 ))
    mat (c ,seal ,(86 ,58 ,16 ),(238 ,200 ,110 ),1.6 ,1. )
    c .over ((40 ,120 ,220 ),c .mask (poly ([(96 ,126 ),(104 ,134 ),(96 ,142 ),(88 ,134 )])))
    glow (c ,c .mask (poly ([(96 ,126 ),(104 ,134 ),(96 ,142 ),(88 ,134 )])),(80 ,180 ,255 ),4 ,.9 )
    tal =c .mask (poly ([(118 ,110 ),(130 ,110 ),(128 ,164 ),(116 ,164 )]))
    c .over ((236 ,206 ,90 ),tal *.92 )
    for k in range (5 ):
        y =117 +k *9
        c .over ((180 ,20 ,20 ),c .mask (lineM ([(119 ,y ),(127 ,y +3 )],1.6 )))
    return c .image ()
TRI_BITS =[(1 ,1 ,1 ),(0 ,1 ,1 ),(1 ,0 ,1 ),(0 ,0 ,1 ),(1 ,1 ,0 ),(0 ,1 ,0 ),(1 ,0 ,0 ),(0 ,0 ,0 )]
def bagua_mirror (c ,cx ,cy ,s =1. ,glowk =1. ,spin =0. ):
    nz =fbm (c .X /30 ,c .Y /30 ,4 ,81 )
    oct_ =[(cx +math .cos (spin +(k +.5 )*TAU /8 )*74 *s ,cy +math .sin (spin +(k +.5 )*TAU /8 )*74 *s )for k in range (8 )]
    frame =c .mask (poly (oct_ ))
    mat (c ,frame ,(60 ,14 ,10 ),(196 ,58 ,36 ),2.6 *s ,.5 ,nz ,.4 )
    inner =[(cx +math .cos (spin +(k +.5 )*TAU /8 )*64 *s ,cy +math .sin (spin +(k +.5 )*TAU /8 )*64 *s )for k in range (8 )]
    c .over ((120 ,24 ,16 ),np .clip (c .mask (poly (oct_ ))-c .mask (poly (inner )),0 ,1 )*0 +c .mask (lineM (inner +inner [:1 ],1.6 *s ))*.8 )
    for k in range (8 ):
        a =spin +k *TAU /8 -math .pi /2
        for j ,b in enumerate (TRI_BITS [k ]):
            r =(44 +j *7 )*s ;w =11 *s
            ux ,uy =math .cos (a ),math .sin (a );vx ,vy =-uy ,ux
            px ,py =cx +ux *r ,cy +uy *r
            segs =[(-w ,w )]if b else [(-w ,-w *.22 ),(w *.22 ,w )]
            for s0 ,s1 in segs :
                m =c .mask (lineM ([(px +vx *s0 ,py +vy *s0 ),(px +vx *s1 ,py +vy *s1 )],2.6 *s ))
                mat (c ,m ,(110 ,78 ,18 ),(255 ,226 ,130 ),.6 *s ,1. )
    mr =33 *s
    mm =c .mask (ell (cx -mr ,cy -mr ,cx +mr ,cy +mr ))
    mat (c ,mm ,(96 ,70 ,30 ),(226 ,200 ,140 ),2.4 *s ,.5 )
    d =np .sqrt ((c .X -cx +9 *s )**2 +(c .Y -cy +9 *s )**2 )
    c .add ((255 ,240 ,200 ),mm *gs (d ,11 *s )*.45 )
    glow (c ,mm ,(255 ,200 ,80 ),9 *s ,.35 *glowk )
    tj =c .mask (ell (cx -11 *s ,cy -11 *s ,cx +11 *s ,cy +11 *s ))
    half =(c .X >cx )*1.
    c .over ((130 ,90 ,30 ),tj *half *.55 )
    for sgn in (-1 ,1 ):
        m =c .mask (ell (cx -5.5 *s ,cy +sgn *5.5 *s -5.5 *s ,cx +5.5 *s ,cy +sgn *5.5 *s +5.5 *s ))
        c .over ((130 ,90 ,30 )if sgn >0 else (250 ,230 ,170 ),m *.55 )
    c .over ((150 ,108 ,40 ),c .mask (lineM ([(cx +11 *s *math .cos (t ),cy +11 *s *math .sin (t ))for t in np .linspace (0 ,TAU ,40 )],1.2 *s ))*.7 )
def icon_bagua ():
    c =Cv (IC ,IC )
    glow (c ,c .mask (ell (30 ,30 ,162 ,162 ),18 ),(255 ,190 ,60 ),8 ,.4 )
    c .over ((200 ,30 ,30 ),c .mask (lineM ([(96 ,160 ),(98 ,176 ),(95 ,188 )],3 )))
    c .over ((220 ,40 ,30 ),c .mask (poly ([(91 ,172 ),(101 ,172 ),(104 ,186 ),(88 ,186 )])))
    bagua_mirror (c ,96 ,92 ,.98 )
    return c .image ()
def wheel (c ,cx ,cy ,s ,spin ,flame_ph ,glowk =1. ):
    d =np .sqrt ((c .X -cx )**2 +(c .Y -cy )**2 )/s ;th =np .arctan2 (c .Y -cy ,c .X -cx )
    u =(th -spin )/TAU
    fl =fbm (u *1 +flame_ph *.37 ,d /90 -flame_ph *.5 ,6 ,91 )
    tongue =np .clip (((np .sin ((th -spin )*6 +d *.06 )*.5 +.5 )*.7 +fl *.9 -.62 )*2.2 ,0 ,1 )
    band =np .clip (1 -np .abs (d -50 )/(12 +26 *fl ),0 ,1 )*(d >30 )
    flame =np .clip (band *(tongue *1.6 +.25 ),0 ,1 )
    c .add ((255 ,60 ,10 ),blurA (flame ,2.2 *s )*.55 *glowk )
    c .over (mix ((190 ,26 ,6 ),(255 ,160 ,40 ),fl *flame ),np .clip (flame *1.1 ,0 ,1 )*.88 )
    c .add ((255 ,220 ,120 ),np .clip (flame -.75 ,0 ,1 )*1.4 )
    ring =np .clip (1 -np .abs (d -38 )/5.5 ,0 ,1 )
    ring =(ring >0 )*1.
    ring =blurA (ring ,.3 )
    spokes =np .zeros_like (d )
    for k in range (8 ):
        a =spin +k *TAU /8
        x1 ,y1 =cx +math .cos (a )*12 *s ,cy +math .sin (a )*12 *s ;x2 ,y2 =cx +math .cos (a )*36 *s ,cy +math .sin (a )*36 *s
        spokes =np .maximum (spokes ,c .mask (lineM ([(x1 ,y1 ),(x2 ,y2 )],3.2 *s )))
    hub =c .mask (ell (cx -12 *s ,cy -12 *s ,cx +12 *s ,cy +12 *s ))
    m =np .maximum (np .maximum (ring ,spokes ),hub )
    mat (c ,m ,(110 ,56 ,10 ),(255 ,214 ,110 ),1.6 *s ,1. ,fbm (c .X /20 ,c .Y /20 ,4 ,92 ),.2 )
    for k in range (12 ):
        a =spin +k *TAU /12
        pts =[(cx +math .cos (a -.12 )*42 *s ,cy +math .sin (a -.12 )*42 *s ),(cx +math .cos (a +.2 )*52 *s ,cy +math .sin (a +.2 )*52 *s ),(cx +math .cos (a +.14 )*42 *s ,cy +math .sin (a +.14 )*42 *s )]
        mat (c ,c .mask (poly (pts )),(140 ,40 ,10 ),(255 ,150 ,60 ),1 *s ,.8 )
    c .over ((255 ,90 ,30 ),c .mask (ell (cx -5 *s ,cy -5 *s ,cx +5 *s ,cy +5 *s )))
    glow (c ,c .mask (ell (cx -5 *s ,cy -5 *s ,cx +5 *s ,cy +5 *s )),(255 ,120 ,40 ),4 *s ,.9 )
def icon_huolun ():
    c =Cv (IC ,IC )
    glow (c ,c .mask (ell (30 ,30 ,162 ,162 ),18 ),(255 ,80 ,20 ),8 ,.35 )
    pts =[(40 +k *14 ,150 +math .sin (k *.9 )*10 )for k in range (9 )]
    c .over ((190 ,20 ,30 ),c .mask (lineM (pts ,6 )))
    c .add ((255 ,90 ,80 ),c .mask (lineM ([(x ,y -2 )for x ,y in pts ],1.4 ))*.6 )
    wheel (c ,96 ,90 ,1.3 ,.2 ,1.3 )
    return c .image ()
def icon_qianjian ():
    c =Cv (IC ,IC )
    glow (c ,c .mask (ell (40 ,40 ,152 ,152 ),20 ),(255 ,200 ,80 ),6 ,.3 )
    coinsword (c ,94 ,100 ,-math .pi /4 ,.92 ,.4 )
    return c .image ()
def icon_feizhen ():
    c =Cv (IC ,IC )
    glow (c ,c .mask (ell (40 ,40 ,152 ,152 ),20 ),(120 ,190 ,255 ),6 ,.3 )
    pts =[(46 +k *12 ,150 -k *6 +math .sin (k )*5 )for k in range (9 )]
    c .over ((220 ,60 ,70 ),c .mask (lineM (pts ,1.6 ))*.85 )
    for i ,a in enumerate ([-.95 ,-.78 ,-.61 ]):
        needle (c ,92 +i *8 ,102 -i *2 ,a ,1.6 )
    for x ,y in [(148 ,38 ),(136 ,30 ),(156 ,56 )]:
        m =c .mask (poly ([(x -7 ,y ),(x ,y -1.4 ),(x +7 ,y ),(x ,y +1.4 )]));m2 =c .mask (poly ([(x ,y -7 ),(x +1.4 ,y ),(x ,y +7 ),(x -1.4 ,y )]))
        c .add ((230 ,245 ,255 ),np .maximum (m ,m2 ))
    return c .image ()
def sword_fall ():
    c =Cv (96 ,256 )
    tr =c .mask (poly ([(42 ,0 ),(54 ,0 ),(51 ,150 ),(45 ,150 )]),3 )
    c .add ((90 ,180 ,255 ),tr *.45 )
    for k in range (3 ):
        tk =c .mask (lineM ([(48 +(k -1 )*9 ,10 +k *10 ),(48 +(k -1 )*4 ,150 )],1.2 ),1 )
        c .add ((170 ,220 ,255 ),tk *.5 )
    jian (c ,48 ,166 ,math .pi /2 ,.58 ,1.2 ,0 )
    return c .image ()
def fx_xsw_mark (fi ,n =6 ):
    c =Cv (256 ,256 );gx ,gy =128 ,128
    dx =(c .X -gx )/112 ;dy =(c .Y -gy )/(112 *.55 );r =np .sqrt (dx *dx +dy *dy );th =np .arctan2 (dy ,dx )
    ph =fi /n
    disk =np .clip ((.98 -r )/.06 ,0 ,1 )
    c .over ((6 ,18 ,36 ),disk *.45 )
    c .add ((30 ,90 ,200 ),gs (r ,.55 )*.35 )
    for rr ,w in ((.95 ,.03 ),(.74 ,.022 ),(.3 ,.02 )):
        m =gs (r -rr ,w )
        c .over ((150 ,210 ,255 ),np .clip (m *1.2 ,0 ,1 )*.9 );c .add ((60 ,150 ,255 ),blurA (m ,2.5 )*.6 )
    for k in range (8 ):
        a =k *TAU /8 +ph *TAU /8
        for j ,b in enumerate (TRI_BITS [k ]):
            rr =.8 +j *.05 ;w =.07
            ux ,uy =math .cos (a ),math .sin (a );vx ,vy =-uy ,ux
            segs =[(-w ,w )]if b else [(-w ,-w *.25 ),(w *.25 ,w )]
            for s0 ,s1 in segs :
                p0 =(gx +(ux *rr +vx *s0 )*112 ,gy +(uy *rr +vy *s0 )*112 *.55 )
                p1 =(gx +(ux *rr +vx *s1 )*112 ,gy +(uy *rr +vy *s1 )*112 *.55 )
                m =c .mask (lineM ([p0 ,p1 ],2 ))
                c .over ((200 ,235 ,255 ),m );c .add ((60 ,160 ,255 ),blurA (m ,2 )*.5 )
    for k in range (4 ):
        a =k *TAU /4 -ph *TAU /4
        pts =[]
        for x ,y in [(.32 ,-.035 ),(.68 ,-.02 ),(.72 ,0 ),(.68 ,.02 ),(.32 ,.035 )]:
            ca ,sa =math .cos (a ),math .sin (a )
            pts .append ((gx +(x *ca -y *sa )*112 ,gy +(x *sa +y *ca )*112 *.55 ))
        m =c .mask (poly (pts ))
        c .over ((170 ,225 ,255 ),m *.85 );c .add ((60 ,150 ,255 ),blurA (m ,2.5 )*.5 )
    return c .image ()
def fx_xsw (q ,fi ):
    c =Cv (256 ,256 );gx ,gy =128 ,168
    dx =(c .X -gx )/112 ;dy =(c .Y -gy )/(112 *.55 );r =np .sqrt (dx *dx +dy *dy );th =np .arctan2 (dy ,dx )
    nz =fbm (th /TAU +.5 ,r *.6 ,8 ,301 )
    cr =R (310 )
    crk =np .zeros_like (r )
    for k in range (9 ):
        a =cr .uniform (0 ,TAU );L =cr .uniform (.45 ,.95 )*min (1 ,q /.2 )
        pts =[(gx ,gy )]
        for j in range (1 ,5 ):
            aa =a +cr .uniform (-.35 ,.35 )
            pts .append ((gx +math .cos (aa )*112 *L *j /4 ,gy +math .sin (aa )*61 *L *j /4 ))
        crk =np .maximum (crk ,c .mask (lineM (pts ,2.2 -0 )))
    fade =1 -max (0 ,q -.55 )/.45
    c .over ((10 ,16 ,30 ),crk *.8 *fade )
    c .add ((90 ,180 ,255 ),blurA (crk ,1.5 )*.9 *fade *(1 -q *.4 ))
    rr =.15 +.88 *ease (q ,2.6 );wd =.1 *(1 -q *.5 )
    ring =gs (r -rr ,wd )*(.7 +.5 *nz )*(1 -q )**.8
    c .over (mix ((120 ,190 ,255 ),(240 ,250 ,255 ),nz ),np .clip (ring *1.3 ,0 ,1 )*.9 )
    c .add ((60 ,150 ,255 ),blurA (ring ,4 )*.6 *(1 -q ))
    if q <.85 :
        for k in range (6 ):
            a =k *TAU /6 +.3
            d0 =20 +90 *ease (q ,2 )
            px ,py =gx +math .cos (a )*d0 ,gy +math .sin (a )*d0 *.55 -6
            arc =[(px +math .cos (a +t )*22 *(1 -q *.4 ),py +math .sin (a +t )*22 *(1 -q *.4 )*.55 )for t in np .linspace (-1.1 ,1.1 ,14 )]
            m =c .mask (lineM (arc ,4.2 *(1 -q )+.6 ))
            c .over ((220 ,240 ,255 ),m *(1 -q ));c .add ((80 ,170 ,255 ),blurA (m ,2.5 )*.7 *(1 -q ))
    sa =1 if q <.55 else max (0 ,1 -(q -.55 )/.35 )
    if sa >0 :
        sub =Cv (256 ,256 );jian (sub ,gx ,gy -62 ,math .pi /2 ,.92 ,1. )
        cut =np .clip ((gy +2 -sub .Y )/3 ,0 ,1 )
        k =sa *cut
        c .rgb =sub .rgb *k [...,None ]+c .rgb *(1 -sub .a *k )[...,None ];c .a =sub .a *k +c .a *(1 -sub .a *k )
    if q <.4 :
        pil =gs ((c .X -gx )/(14 +30 *q ),1 )*np .clip ((gy +10 -c .Y )/200 ,0 ,1 )*(1 -q /.4 )
        c .add ((170 ,220 ,255 ),pil *.9 )
        c .add ((230 ,245 ,255 ),gs (r ,.3 )*(1 -q /.4 ))
    rng =R (330 )
    for i in range (26 ):
        a =rng .uniform (-math .pi *.95 ,-math .pi *.05 );sp =rng .uniform (60 ,180 );t =q *rng .uniform (.8 ,1.1 )
        px =gx +math .cos (a )*sp *t ;py =gy -6 +math .sin (a )*sp *t +220 *t *t
        if py >gy +40 or t <.03 or q >.9 :continue
        L =5 *(1 -q )
        m =c .mask (lineM ([(px ,py ),(px -math .cos (a )*L ,py -math .sin (a )*L )],1.6 ))
        c .add ((200 ,235 ,255 ),m )
    return c .image ()
def fx_bbeam (q ,fi ):
    c =Cv (512 ,64 );oy =32
    u =c .X /512 ;v =(c .Y -oy )/16
    widen =1.3 if q <.15 else (1 -max (0 ,q -.5 )/.5 *.8 )
    tip =np .clip ((1 -u )/.05 ,0 ,1 )*np .clip (u /.02 ,0 ,1 )
    nz =fbm (u *2 -q *3 ,v *.3 +.5 ,8 ,401 +fi )
    c .add ((255 ,150 ,20 ),gs (v /widen ,1.7 )*tip *.8 )
    edge =gs (np .abs (v /widen )-.6 ,.3 )*tip *(.6 +.6 *nz )
    c .over ((255 ,206 ,90 ),np .clip (edge ,0 ,1 )*.95 )
    core =gs (v /widen ,.5 )*tip
    c .over (mix ((255 ,236 ,170 ),(255 ,255 ,240 ),nz ),np .clip (core *1.4 ,0 ,1 ))
    for k in range (7 ):
        x =((k *76 +fi *14 )%500 )+6 ;b =TRI_BITS [(k +fi )%8 ]
        for j ,bit in enumerate (b ):
            y =oy -7 +j *7
            segs =[(-6 ,6 )]if bit else [(-6 ,-1.6 ),(1.6 ,6 )]
            for s0 ,s1 in segs :
                m =c .mask (lineM ([(x +s0 ,y ),(x +s1 ,y )],1.8 ))
                c .over ((150 ,80 ,10 ),m *.7 *(1 -q *.6 )*min (1 ,widen ))
    rng =R (420 +fi )
    for i in range (16 ):
        x =rng .uniform (10 ,500 );y =oy +rng .normal (0 ,12 *widen );s =rng .uniform (1 ,2.2 )
        m =c .mask (poly ([(x -s *3 ,y ),(x ,y -s ),(x +s *3 ,y ),(x ,y +s )]))
        c .add ((255 ,240 ,180 ),m *.9 *(1 -q *.5 ))
    c .add ((255 ,230 ,150 ),gs (np .sqrt ((c .X /24 )**2 +((c .Y -oy )/20 )**2 ),1 )*(1.2 -q ))
    fade =1 if q <.55 else max (0 ,1 -(q -.55 )/.45 )
    c .a *=fade ;c .rgb *=fade
    return c .image ()
def fx_huolun (fi ,n =8 ):
    c =Cv (128 ,128 )
    wheel (c ,64 ,64 ,.92 ,fi /n *TAU /8 ,fi /n *3.1 )
    return c .image ()
def fx_qjian (fi ):
    c =Cv (192 ,64 );cy =32
    tr =np .clip ((60 -c .X )/60 ,0 ,1 )*(c .X >0 )*gs (c .Y -cy ,5 )
    c .add ((255 ,200 ,80 ),tr *.5 )
    for k in range (3 ):
        x0 =20 -k *14 -fi *2
        c .add ((255 ,214 ,120 ),c .mask (lineM ([(x0 ,cy -9 +k *9 ),(x0 +30 ,cy -9 +k *9 )],1.2 ),1 )*.4 )
    coinsword (c ,104 ,cy ,0 ,.62 ,fi *1.6 )
    return c .image ()
def fx_fzhen (fi ):
    c =Cv (96 ,32 );cy =16
    tr =np .clip ((60 -c .X )/60 ,0 ,1 )*gs (c .Y -cy ,1.8 +.6 *(fi %2 ))*(c .X <60 )
    c .add ((150 ,210 ,255 ),tr *.8 )
    needle (c ,62 ,cy ,0 ,.62 )
    gl =.6 +.4 *math .sin (fi *1.6 )
    x ,y =86 ,cy
    m =c .mask (poly ([(x -8 *gl ,y ),(x ,y -1.2 ),(x +8 *gl ,y ),(x ,y +1.2 )]));m2 =c .mask (poly ([(x ,y -6 *gl ),(x +1.2 ,y ),(x ,y +6 *gl ),(x -1.2 ,y )]))
    c .add ((255 ,255 ,255 ),np .maximum (m ,m2 ))
    return c .image ()
if __name__ =='__main__':
    icons =[icon_box (),icon_bagua (),icon_huolun (),icon_qianjian (),icon_feizhen ()]
    save_sheet (icons ,'gw_xian_icons',80 )
    for k ,im in zip (['tgjx','bagua','huolun','qianjian','feizhen'],icons ):im .save (f'{OUT }/ic_{k }.png')
    sf =sword_fall ();sf .save (f'{OUT }/gw_xsw_fall.png');sf .save (f'{OUT }/gw_xsw_fall.webp','WEBP',quality =80 ,alpha_quality =80 ,method =6 )
    print ('icons');sys .stdout .flush ()
    save_sheet ([fx_xsw (i /9 ,i )for i in range (10 )],'fx_xsw');print ('xsw')
    save_sheet ([fx_xsw_mark (i )for i in range (6 )],'fx_xsw_mark');print ('mark')
    save_sheet ([fx_bbeam (i /5 ,i )for i in range (6 )],'fx_bgbeam');print ('beam')
    save_sheet ([fx_huolun (i )for i in range (8 )],'fx_huolun',75 );print ('wheel')
    save_sheet ([fx_qjian (i )for i in range (4 )],'fx_qjian',75 );print ('qjian')
    save_sheet ([fx_fzhen (i )for i in range (4 )],'fx_fzhen',80 );print ('fzhen')
