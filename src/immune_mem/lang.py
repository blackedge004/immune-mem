"""Dependency-free English/Spanish text analysis for recall.

Everything here is deterministic: accent folding, chat-shorthand expansion, stopwords, a light
suffix stemmer, and a small bilingual glossary that lets an English question reach a Spanish
memory (and vice versa) without any model installed.

Stems are always a *prefix* of the folded word, so each stem doubles as an FTS5 prefix query.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

LANG_MODES = ("auto", "en", "es")
DEFAULT_LANG = "auto"

_WORD_RE = re.compile(r"[^\W_]+")
_GREETING_RE = re.compile(
    r"\b(?:good (?:morning|afternoon|evening|night)|buenos d[ií]as|buenas (?:tardes|noches))\b",
    re.IGNORECASE,
)

_STOP_EN = frozenset(
    """
    a about after again all also always am an and any anybody anyone anything are as at be because
    been before being but by came can cannot come could did didn do does doesn doing don done each
    either else ever every everything few for from gave get gets getting give go goes going gone
    good got great had has hasn have haven having he hello help her here hers hey hi him his how i
    if in into is isn it its just keep know let like ll lot made make makes many may maybe me might
    mine more most much must my need needs never next nice no nor not nothing now of off ok okay on
    once one only onto or other our ours out over own please put quite rather re really right said
    same say see shall she should so some something still such sure take tell than thank thanks
    that the their them then there these they thing things think this those though through to too
    try two under until up upon us use used uses using ve very want wants was wasn way we well went
    were weren what whats when where which while who whom whose why will with within without won
    would wouldn yeah yes yet you your yours remember remind
    """.split()
)
_STOP_ES = frozenset(
    """
    a acaso ademas ahi ahora al algo alguien algun alguna algunas alguno algunos alla alli ante
    antes aquel aquella aquellas aquello aquellos aqui asi aun aunque ayer bajo bastante bien buen
    buena buenas bueno buenos cada casi cierto claro como con contra cosa cosas creo cual cuales
    cualquier cuando cuanta cuantas cuanto cuantos cuyo da dame dar das de debe deberia debo decir
    deja dejar del demas dentro desde despues di dice dices dicho dime dio donde dos e el ella ellas
    ello ellos en entonces entre era eran eres es esa esas ese eso esos esta estaba estaban estan
    estar estas este esto estos estoy etc fue fuera fueron gracias gran ha haber habia hace hacen
    hacer haces hacia haga hago han has hasta hay haz he hecho hemos hicimos hizo hola hoy igual
    incluso ir jamas junto la las le les lo los luego mal mas me mejor menos mi mia mias mientras
    mio mios mis misma mismas mismo mismos mucha muchas mucho muchos muy nada nadie ni ningun
    ninguna ninguno no nos nosotros nuestra nuestras nuestro nuestros nunca o os otra otras otro
    otros para parece pero poca pocas poco pocos podemos poder podria pon poner por porque pronto
    pude puede pueden puedes puedo pues puse que quien quienes quiere quieres quiero sabe sabes se
    sea sean segun ser sera seria si sido siempre siendo sin sino sobre sois solo somos son soy su
    sus suya suyo tal tambien tampoco tan tanta tanto te tendria tener tengo tenia ti tiene tienen
    tienes toca toda todas todavia todo todos tras tu tus tuve tuya tuyo u un una unas uno unos usa
    usar usas uso va vale vamos van vas vaya ve veces ver vez voy vosotros y ya yo
    recuerda recuerdas recuerdame acuerdas
    """.split()
)

# Everyday words that count as evidence but can never surface a memory on their own.
_WEAK_WORDS = """
    address app call change check code config current data date day default detail error example
    fail failure file find fix home idea info issue line list look message mode month name new note
    number old open option page people person place plan problem project question run screen server
    service set setting show start state status stop system test text time today tomorrow type
    update user value version week word work working write year yesterday
    abrir actual ajuste ano arreglar archivo buscar cambiar cambio caso codigo dato dia ejemplo
    empezar encontrar estado fallo falla fecha forma funcionar gente hora idea lista lugar llamar
    manana manera mensaje mes minuto modo momento necesitar nombre nota nuevo numero opcion pagina
    palabra pantalla parte pasar persona primero probar problema programa proyecto prueba pregunta
    punto semana servicio servidor sistema tema texto tiempo tipo trabajo usuario valor viejo
""".split()

_SHORTHAND_ES = {
    "q": "que",
    "k": "que",
    "pq": "porque",
    "xq": "porque",
    "porq": "porque",
    "tb": "tambien",
    "tmb": "tambien",
    "dnd": "donde",
    "cnd": "cuando",
    "xa": "para",
    "aunq": "aunque",
    "bn": "bien",
    "msj": "mensaje",
    "contra": "contrasena",
    "finde": "fin de semana",
}
_SHORTHAND_EN = {
    "pls": "please",
    "plz": "please",
    "thx": "thanks",
    "bday": "birthday",
    "appt": "appointment",
    "u": "you",
    "ur": "your",
    "wanna": "want",
}
_KEEP_SHORT = frozenset(
    "ip pc tv os ai ia vm ci cd ui ux id db js ts go py qa ssh usb gb tb mb ps pr hp lg".split()
)

_SUFFIX_ES = (
    "aciones",
    "acion",
    "amiento",
    "imiento",
    "mente",
    "iendo",
    "ando",
    "ados",
    "adas",
    "idos",
    "idas",
    "aron",
    "ieron",
    "aba",
    "ado",
    "ada",
    "ido",
    "ida",
    "ar",
    "er",
    "ir",
)
_SUFFIX_EN = ("ations", "ation", "ings", "ing", "edly", "ied", "ies", "ed", "ly", "er")

# One concept per line, English forms before the bar, Spanish forms after it.
_GLOSSARY = """
account | cuenta
address | direccion
alarm alert | alarma alerta aviso
allergy allergic | alergia alergico
anniversary | aniversario
appointment | cita
apartment flat | piso apartamento
backup | respaldo copia
bakery bread | panaderia pan
balance | saldo
bank | banco
bathroom | bano
battery | bateria pila
bed bedroom | cama dormitorio
bicycle bike | bicicleta bici
bill invoice | factura recibo
birthday | cumpleanos cumple
black | negro
blood | sangre
blue | azul
boiler heater | caldera calentador
book | libro
boss manager | jefe
bottle | botella
branch | rama
breakfast | desayuno
bridge | puente
brother | hermano
browser | navegador
budget | presupuesto
build | compilacion compilar
button | boton
cable | cable
camera | camara
car vehicle | coche auto vehiculo
card | tarjeta
cat | gato
charger charge | cargador cargar
child children kid | hijo nino
city town | ciudad pueblo
class lesson | clase
clean cleaning | limpiar limpieza
client customer | cliente
clothes | ropa
cloud | nube
coffee | cafe
color colour | color
computer | ordenador computadora
connection connect | conexion conectar
contract | contrato
country | pais
crash | cuelgue colgarse
database db | base
daughter | hija
deadline due | plazo vencimiento
debt | deuda
delete remove | borrar eliminar
dentist | dentista
deploy deployment release | despliegue desplegar
desk | escritorio
developer | desarrollador
dinner | cena
disk drive | disco
doctor | medico doctor
dog | perro
door | puerta
download | descarga descargar
email mail | correo
employee staff | empleado
encryption encrypt | cifrado cifrar
engine motor | motor
environment env | entorno
exam | examen
expire expiry | caducar caducidad
family | familia
father dad | padre papa
favorite favourite | favorito
fee price cost | precio coste tarifa
film movie | pelicula
flight | vuelo
floor | suelo planta
folder directory | carpeta directorio
food | comida
friend | amigo
fridge refrigerator | nevera frigorifico
friday | viernes
game | juego
garage | garaje
garden | jardin
gas | gas
gift | regalo
girlfriend | novia
glasses | gafas
green | verde
grandmother grandma | abuela
grandfather grandpa | abuelo
guitar | guitarra
gym | gimnasio
hair hairdresser | pelo peluqueria
half | mitad
headphones | auriculares cascos
health | salud
height | altura
holiday vacation | vacaciones
hospital | hospital
house | casa
husband | marido
insurance | seguro
interview | entrevista
key | llave clave
keyboard | teclado
kitchen | cocina
language | idioma lenguaje
laptop | portatil
laundry washing | lavadora colada
lawyer | abogado
leak | fuga
library | biblioteca libreria
license licence | licencia
light lamp | luz lampara
limit | limite
lock locked | bloqueo bloqueado cerradura
loan mortgage | prestamo hipoteca
login | sesion acceso
lunch | almuerzo comida
machine | maquina
meat | carne
medicine medication | medicina medicamento
meeting | reunion
memory | memoria
milk | leche
monday | lunes
money | dinero
morning | manana
mother mom mum | madre mama
mouse | raton
music | musica
neighbor neighbour | vecino
network | red
night | noche
nut nuts | nuez frutos
office | oficina
order | pedido
oven | horno
package parcel | paquete
paint | pintura pintar
parking | aparcamiento parking
partner | pareja socio
passport | pasaporte
password passwd pwd | contrasena clave
payment pay | pago pagar
permission | permiso
pet | mascota
phone mobile | telefono movil
photo picture | foto
plant | planta
plumber | fontanero
port | puerto
power electricity | luz electricidad corriente
pressure | presion
printer print | impresora imprimir
purchase buy | compra comprar
query | consulta
queue | cola
rain | lluvia
recipe | receta
red | rojo
refund | reembolso
rent | alquiler
repair | reparar reparacion
report | informe
repository repo | repositorio
restart reboot | reiniciar reinicio
restaurant | restaurante
review | revision revisar
room | habitacion sala
router | router
salary wage | sueldo salario
saturday | sabado
save | guardar
school | colegio escuela
screen monitor | pantalla monitor
script | script
search | busqueda buscar
season | temporada
secret | secreto
security | seguridad
send | enviar mandar
serial | serie
server | servidor
shoe shoes | zapato zapatilla
shop store | tienda
shower | ducha
sister | hermana
size | talla tamano
sleep | dormir sueno
slow | lento
software | programa software
son | hijo
speed | velocidad
spring | primavera
station | estacion
storage | almacenamiento
street | calle
subscription | suscripcion
summer | verano
sunday | domingo
supplier vendor | proveedor
swimming pool | piscina
table | mesa tabla
tax | impuesto
teacher | profesor
team | equipo
temperature | temperatura
thursday | jueves
ticket | billete entrada
timeout | espera
timezone | horaria huso
toilet | vater inodoro
token | token
tool | herramienta
train | tren
training workout | entrenamiento entrenar
translate translation | traducir traduccion
trash garbage rubbish | basura
travel trip | viaje viajar
tuesday | martes
tyre tire | neumatico rueda
umbrella | paraguas
university | universidad
upgrade | actualizacion actualizar
upload | subida subir
vaccine vaccination | vacuna vacunacion
vet veterinarian | veterinario
wall | pared muro
warranty guarantee | garantia
water | agua
wednesday | miercoles
weight weigh | peso pesar
white | blanco
wife | esposa mujer
window | ventana
wine | vino
winter | invierno
work job | trabajo
"""


def normalize_lang(lang: str | None) -> str:
    """Return a supported language mode, defaulting to ``auto``; raises on unknown values."""
    mode = (lang or DEFAULT_LANG).strip().lower()
    if mode not in LANG_MODES:
        raise ValueError(f"Unsupported language mode {lang!r}; use one of {', '.join(LANG_MODES)}.")
    return mode


def fold(text: str) -> str:
    """Lowercase and strip accents (``Contraseña`` -> ``contrasena``)."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def _strip_suffix(word: str, suffixes: tuple[str, ...], min_stem: int) -> str | None:
    for suffix in suffixes:
        if word.endswith(suffix) and len(word) - len(suffix) >= min_stem:
            return word[: -len(suffix)]
    return None


@lru_cache(maxsize=16384)
def stem(word: str, lang: str = DEFAULT_LANG) -> str:
    """Light en/es stemmer. The result is always a prefix of ``word``; codes are untouched."""
    if any(ch.isdigit() for ch in word) or not word.isascii():
        return word
    if len(word) < 5:
        return word[:-1] if len(word) == 4 and word.endswith("s") and word[-2] != "s" else word
    if word.endswith("ss"):
        return word
    suffixes = {"en": _SUFFIX_EN, "es": _SUFFIX_ES}.get(lang, _SUFFIX_ES + _SUFFIX_EN)
    cut = _strip_suffix(word, suffixes, 4)
    if cut is None:
        cut = word
        if cut.endswith("es") and len(cut) >= 6:
            cut = cut[:-2]
        elif cut.endswith("s"):
            cut = cut[:-1]
    # Final vowels and a doubled consonant carry gender/tense, not meaning.
    if len(cut) >= 5 and cut[-1] in "aeoiy":
        cut = cut[:-1]
    if len(cut) >= 5 and cut[-1] == cut[-2] and cut[-1] not in "aeiouls":
        cut = cut[:-1]
    return cut


def _stopwords(lang: str) -> frozenset[str]:
    return {"en": _STOP_EN, "es": _STOP_ES}.get(lang, _STOP_EN | _STOP_ES)


def clean_query(text: str, lang: str = DEFAULT_LANG) -> str:
    """Drop greetings and expand chat shorthand (``xq`` -> ``porque``, ``bday`` -> ``birthday``)."""
    text = _GREETING_RE.sub(" ", " ".join(text.split()))
    table: dict[str, str] = {}
    if lang != "es":
        table.update(_SHORTHAND_EN)
    if lang != "en":
        table.update(_SHORTHAND_ES)
    return _WORD_RE.sub(lambda m: table.get(m.group(0).lower(), m.group(0)), text)


def terms(text: str, lang: str = DEFAULT_LANG) -> list[str]:
    """Ordered content stems of ``text`` (duplicates kept); identifiers split on ``_ . - /``."""
    stop = _stopwords(lang)
    out: list[str] = []
    for word in _WORD_RE.findall(fold(text)):
        if word in stop:
            continue
        if word.isascii() and len(word) < 3 and not word.isdigit() and word not in _KEEP_SHORT:
            continue
        if len(word) < 2 and word.isascii():
            continue
        out.append(stem(word, lang))
    return out


@lru_cache(maxsize=3)
def weak_stems(lang: str = DEFAULT_LANG) -> frozenset[str]:
    """Stems of everyday words that must never surface a memory by themselves."""
    return frozenset(stem(w, lang) for w in _WEAK_WORDS)


@lru_cache(maxsize=3)
def _glossary(lang: str) -> dict[str, frozenset[str]]:
    table: dict[str, set[str]] = {}
    for line in _GLOSSARY.strip().splitlines():
        words = {stem(w, lang) for w in line.replace("|", " ").split()}
        for word in words:
            table.setdefault(word, set()).update(words - {word})
    return {k: frozenset(v) for k, v in table.items()}


def translations(term: str, lang: str = DEFAULT_LANG) -> frozenset[str]:
    """Glossary equivalents of a stem. Only active in ``auto``, where both languages mix."""
    return _glossary(lang).get(term, frozenset()) if lang == DEFAULT_LANG else frozenset()
