//! Static Spanish lookup tables for text normalization.

/// Single-word Spanish cardinals from 0 to 29.
pub(crate) const ONES: [&str; 30] = [
    "cero",
    "uno",
    "dos",
    "tres",
    "cuatro",
    "cinco",
    "seis",
    "siete",
    "ocho",
    "nueve",
    "diez",
    "once",
    "doce",
    "trece",
    "catorce",
    "quince",
    "dieciséis",
    "diecisiete",
    "dieciocho",
    "diecinueve",
    "veinte",
    "veintiuno",
    "veintidós",
    "veintitrés",
    "veinticuatro",
    "veinticinco",
    "veintiséis",
    "veintisiete",
    "veintiocho",
    "veintinueve",
];

/// Spanish tens (index 3..=9).
pub(crate) const TENS: [&str; 10] = [
    "",
    "",
    "",
    "treinta",
    "cuarenta",
    "cincuenta",
    "sesenta",
    "setenta",
    "ochenta",
    "noventa",
];

/// Spanish hundreds (index 1..=9).
pub(crate) const HUNDREDS: [&str; 10] = [
    "",
    "ciento",
    "doscientos",
    "trescientos",
    "cuatrocientos",
    "quinientos",
    "seiscientos",
    "setecientos",
    "ochocientos",
    "novecientos",
];

/// Spanish ordinal stems completed by `-o` or `-a`.
pub(crate) const ORDINAL_ONES: [&str; 10] = [
    "", "primer", "segund", "tercer", "cuart", "quint", "sext", "séptim", "octav", "noven",
];

pub(crate) const ORDINAL_TENS: [&str; 10] = [
    "",
    "décim",
    "vigésim",
    "trigésim",
    "cuadragésim",
    "quincuagésim",
    "sexagésim",
    "septuagésim",
    "octogésim",
    "nonagésim",
];

pub(crate) const ORDINAL_HUNDREDS: [&str; 10] = [
    "",
    "centésim",
    "ducentésim",
    "tricentésim",
    "cuadringentésim",
    "quingentésim",
    "sexcentésim",
    "septingentésim",
    "octingentésim",
    "noningentésim",
];

pub(crate) const MONTHS: [&str; 12] = [
    "enero",
    "febrero",
    "marzo",
    "abril",
    "mayo",
    "junio",
    "julio",
    "agosto",
    "septiembre",
    "octubre",
    "noviembre",
    "diciembre",
];

pub(crate) fn lookup_month(word: &str) -> Option<u64> {
    match word {
        "enero" | "ene." => Some(1),
        "febrero" | "feb." => Some(2),
        "marzo" | "mar." => Some(3),
        "abril" | "abr." => Some(4),
        "mayo" | "may." => Some(5),
        "junio" | "jun." => Some(6),
        "julio" | "jul." => Some(7),
        "agosto" | "ago." => Some(8),
        "septiembre" | "setiembre" | "sep." | "sept." | "set." => Some(9),
        "octubre" | "oct." => Some(10),
        "noviembre" | "nov." => Some(11),
        "diciembre" | "dic." => Some(12),
        _ => None,
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Forms {
    pub one: &'static str,
    pub many: &'static str,
}

pub(crate) const CURRENCY_KEYS: &[&str] = &[
    "MEX$", "mex$", "Ptas", "ptas", "US$", "us$", "RD$", "U$S", "USD", "usd", "MXN", "mxn", "EUR",
    "eur", "CZK", "PLN", "GBP", "JPY", "jpy", "CRC", "crc", "NIO", "nio", "PAB", "pab", "HNL",
    "hnl", "GTQ", "gtq", "BRL", "brl", "BOP", "bop", "CHF", "chf", "HKD", "hkd", "TTD", "ttd",
    "AWG", "awg", "pta", "mdp", "mdd", "R$", "r$", "N$", "Rs", "rs", "kr", "mk", "Fr", "fr", "Bs",
    "$", "€", "£", "¥", "₩", "₡", "₧", "¢", "Q", "q",
];

pub(crate) fn lookup_currency(key: &str) -> Option<Forms> {
    let f = match key {
        "$" | "US$" | "us$" | "U$S" => Forms {
            one: "dólar",
            many: "dólares",
        },
        "€" | "EUR" | "eur" => Forms {
            one: "euro",
            many: "euros",
        },
        "£" | "GBP" => Forms {
            one: "libra",
            many: "libras",
        },
        "¥" | "JPY" | "jpy" => Forms {
            one: "yen",
            many: "yenes",
        },
        "₩" => Forms {
            one: "won",
            many: "wones",
        },
        "₡" | "¢" => Forms {
            one: "colón",
            many: "colones",
        },
        "₧" | "ptas" | "pta" | "Ptas" => Forms {
            one: "peseta",
            many: "pesetas",
        },
        "R$" | "r$" => Forms {
            one: "real",
            many: "reales",
        },
        "USD" | "usd" => Forms {
            one: "dólar estadounidense",
            many: "dólares estadounidenses",
        },
        "MEX$" | "mex$" | "MXN" | "mxn" => Forms {
            one: "peso mexicano",
            many: "pesos mexicanos",
        },
        "CZK" => Forms {
            one: "corona checa",
            many: "coronas checas",
        },
        "PLN" => Forms {
            one: "esloti",
            many: "eslotis",
        },
        "CRC" | "crc" => Forms {
            one: "colón costarricense",
            many: "colones costarricenses",
        },
        "NIO" | "nio" => Forms {
            one: "córdoba",
            many: "córdobas",
        },
        "PAB" | "pab" => Forms {
            one: "balboa",
            many: "balboas",
        },
        "HNL" | "hnl" => Forms {
            one: "lempira",
            many: "lempiras",
        },
        "GTQ" | "gtq" | "Q" | "q" => Forms {
            one: "quetzal",
            many: "quetzales",
        },
        "BRL" | "brl" => Forms {
            one: "real brasileño",
            many: "reales brasileños",
        },
        "BOP" | "bop" => Forms {
            one: "peso boliviano",
            many: "pesos bolivianos",
        },
        "CHF" | "chf" => Forms {
            one: "franco suizo",
            many: "francos suizos",
        },
        "HKD" | "hkd" => Forms {
            one: "dólar de Hong Kong",
            many: "dólares de Hong Kong",
        },
        "TTD" | "ttd" => Forms {
            one: "dólar de Trinidad y Tobago",
            many: "dólares de Trinidad y Tobago",
        },
        "AWG" | "awg" => Forms {
            one: "florín arubeño",
            many: "florines arubeños",
        },
        "Rs" | "rs" => Forms {
            one: "rupia",
            many: "rupias",
        },
        "kr" => Forms {
            one: "corona",
            many: "coronas",
        },
        "mk" => Forms {
            one: "marco",
            many: "marcos",
        },
        "Fr" | "fr" => Forms {
            one: "franco",
            many: "francos",
        },
        "RD$" => Forms {
            one: "peso dominicano",
            many: "pesos dominicanos",
        },
        "N$" => Forms {
            one: "nuevo peso",
            many: "nuevos pesos",
        },
        "Bs" => Forms {
            one: "bolívar",
            many: "bolívares",
        },
        "mdp" => Forms {
            one: "millón de pesos",
            many: "millones de pesos",
        },
        "mdd" => Forms {
            one: "millón de dólares",
            many: "millones de dólares",
        },
        _ => return None,
    };
    Some(f)
}

pub(crate) const PREFIXED_CURRENCY_WORDS: &[&str] = &[
    "USD", "usd", "EUR", "eur", "MXN", "mxn", "CRC", "crc", "NIO", "nio", "PAB", "pab", "HNL",
    "hnl", "GTQ", "gtq", "BRL", "brl", "BOP", "bop", "CHF", "chf", "HKD", "hkd", "TTD", "ttd",
    "AWG", "awg", "Rs", "rs", "Fr", "fr", "JPY", "jpy", "GBP", "Q", "q",
];

pub(crate) fn lookup_cents(key: &str) -> Option<Forms> {
    let f = match key {
        "$" | "US$" | "us$" | "USD" | "usd" | "MEX$" | "mex$" | "MXN" | "mxn" | "Q" | "q"
        | "GTQ" | "gtq" | "R$" | "r$" => Forms {
            one: "centavo",
            many: "centavos",
        },
        "€" | "EUR" | "eur" | "₡" => Forms {
            one: "céntimo",
            many: "céntimos",
        },
        "£" | "GBP" => Forms {
            one: "penique",
            many: "peniques",
        },
        _ => return None,
    };
    Some(f)
}

pub(crate) const SCALE_KEYS: &[&str] = &[
    "millones", "billones", "millón", "billón", "mil", "mn", "k", "K",
];

pub(crate) fn lookup_scale(key: &str) -> Option<&'static str> {
    match key {
        "millones" | "millón" | "mn" => Some("millón"),
        "billones" | "billón" => Some("billón"),
        "mil" | "k" | "K" => Some("mil"),
        _ => None,
    }
}

pub(crate) const INCH_FORMS: Forms = Forms {
    one: "pulgada",
    many: "pulgadas",
};

pub(crate) const INCH_MARKS: &[&str] = &["''", "\"", "\u{2033}", "\u{201D}"];

pub(crate) const UNIT_KEYS: &[&str] = &[
    "km/h", "km²", "kWh", "kHz", "MHz", "GHz", "MPH", "mph", "kph", "rpm", "psi", "seg", "min",
    "mts", "cms", "Mpx", "pts", "° C", "° F", "° c", "° K", "° k", "m²", "m³", "km", "cm", "mm",
    "nm", "ha", "kg", "mg", "ml", "TB", "GB", "MB", "KB", "gb", "Hz", "kW", "°C", "°F", "°c", "°K",
    "°k", "/s", "Km", "m2", "oz", "hp", "px", "MP", "″", "°", "℃", "m", "g", "t", "l", "L", "W",
    "V", "K", "s",
];

pub(crate) fn lookup_unit(key: &str) -> Option<Forms> {
    let f = match key {
        "″" => INCH_FORMS,
        "km" | "Km" => Forms {
            one: "kilómetro",
            many: "kilómetros",
        },
        "m" | "mts" => Forms {
            one: "metro",
            many: "metros",
        },
        "cm" | "cms" => Forms {
            one: "centímetro",
            many: "centímetros",
        },
        "mm" => Forms {
            one: "milímetro",
            many: "milímetros",
        },
        "nm" => Forms {
            one: "nanómetro",
            many: "nanómetros",
        },
        "m²" | "m2" => Forms {
            one: "metro cuadrado",
            many: "metros cuadrados",
        },
        "km²" => Forms {
            one: "kilómetro cuadrado",
            many: "kilómetros cuadrados",
        },
        "m³" => Forms {
            one: "metro cúbico",
            many: "metros cúbicos",
        },
        "ha" => Forms {
            one: "hectárea",
            many: "hectáreas",
        },
        "kg" => Forms {
            one: "kilogramo",
            many: "kilogramos",
        },
        "g" => Forms {
            one: "gramo",
            many: "gramos",
        },
        "mg" => Forms {
            one: "miligramo",
            many: "miligramos",
        },
        "t" => Forms {
            one: "tonelada",
            many: "toneladas",
        },
        "l" | "L" => Forms {
            one: "litro",
            many: "litros",
        },
        "ml" => Forms {
            one: "mililitro",
            many: "mililitros",
        },
        "TB" => Forms {
            one: "terabyte",
            many: "terabytes",
        },
        "GB" | "gb" => Forms {
            one: "gigabyte",
            many: "gigabytes",
        },
        "MB" => Forms {
            one: "megabyte",
            many: "megabytes",
        },
        "KB" => Forms {
            one: "kilobyte",
            many: "kilobytes",
        },
        "Hz" => Forms {
            one: "hercio",
            many: "hercios",
        },
        "kHz" => Forms {
            one: "kilohercio",
            many: "kilohercios",
        },
        "MHz" => Forms {
            one: "megahercio",
            many: "megahercios",
        },
        "GHz" => Forms {
            one: "gigahercio",
            many: "gigahercios",
        },
        "W" => Forms {
            one: "vatio",
            many: "vatios",
        },
        "kW" => Forms {
            one: "kilovatio",
            many: "kilovatios",
        },
        "V" => Forms {
            one: "voltio",
            many: "voltios",
        },
        "km/h" | "kph" => Forms {
            one: "kilómetro por hora",
            many: "kilómetros por hora",
        },
        "MPH" | "mph" => Forms {
            one: "milla por hora",
            many: "millas por hora",
        },
        "°C" | "° C" => Forms {
            one: "grado Celsius",
            many: "grados Celsius",
        },
        "°F" | "° F" => Forms {
            one: "grado Fahrenheit",
            many: "grados Fahrenheit",
        },
        "°" => Forms {
            one: "grado",
            many: "grados",
        },
        "°c" | "° c" | "℃" => Forms {
            one: "grado centígrado",
            many: "grados centígrados",
        },
        "K" | "°K" | "° K" => Forms {
            one: "kelvin",
            many: "kelvin",
        },
        "°k" | "° k" => Forms {
            one: "grado kelvin",
            many: "grados kelvin",
        },
        "s" | "seg" => Forms {
            one: "segundo",
            many: "segundos",
        },
        "min" => Forms {
            one: "minuto",
            many: "minutos",
        },
        "/s" => Forms {
            one: "por segundo",
            many: "por segundo",
        },
        "psi" => Forms {
            one: "psi",
            many: "psi",
        },
        "rpm" => Forms {
            one: "revolución por minuto",
            many: "revoluciones por minuto",
        },
        "oz" => Forms {
            one: "onza",
            many: "onzas",
        },
        "kWh" => Forms {
            one: "kilovatio hora",
            many: "kilovatios hora",
        },
        "hp" => Forms {
            one: "caballo de fuerza",
            many: "caballos de fuerza",
        },
        "px" => Forms {
            one: "píxel",
            many: "píxeles",
        },
        "MP" | "Mpx" => Forms {
            one: "megapíxel",
            many: "megapíxeles",
        },
        "pts" => Forms {
            one: "punto",
            many: "puntos",
        },
        _ => return None,
    };
    Some(f)
}

pub(crate) fn lookup_per(key: &str) -> Option<&'static str> {
    match key {
        "h" | "hora" => Some("por hora"),
        "min" => Some("por minuto"),
        "s" | "seg" => Some("por segundo"),
        "día" => Some("por día"),
        "semana" => Some("por semana"),
        "mes" => Some("por mes"),
        "año" | "a" => Some("por año"),
        "kg" => Some("por kilogramo"),
        "g" => Some("por gramo"),
        "t" => Some("por tonelada"),
        "l" | "L" => Some("por litro"),
        "ml" => Some("por mililitro"),
        "km" => Some("por kilómetro"),
        "m" => Some("por metro"),
        "m²" | "m2" => Some("por metro cuadrado"),
        "m³" | "m3" => Some("por metro cúbico"),
        "ha" => Some("por hectárea"),
        "kWh" => Some("por kilovatio hora"),
        "MWh" => Some("por megavatio hora"),
        "oz" => Some("por onza"),
        "persona" => Some("por persona"),
        _ => None,
    }
}

pub(crate) const HOUR_SUFFIXES: &[&str] = &["hrs.", "Hrs.", "hrs", "Hrs", "hs.", "hs", "h.", "h"];
pub(crate) const MORNING_SUFFIXES: &[&str] = &["a. m.", "a.m.", "a.m", "am"];
pub(crate) const EVENING_SUFFIXES: &[&str] = &["p. m.", "p.m.", "p.m", "pm"];

pub(crate) const TIME_ZONES: &[&str] = &[
    "gmt", "utc", "est", "pst", "cst", "mst", "edt", "pdt", "cet", "cest",
];

pub(crate) const ORDINAL_SIGNS: &[&str] = &[".ᵉʳ", "ᵉʳ", ".º", ".ª", ".°", "º", "ª", "°"];
pub(crate) const ORDINAL_SUFFIXES: &[&str] = &[
    ".er", "ero", "era", "er", "ro", "ra", "do", "da", "to", "ta", "vo", "va", "mo", "ma", "no",
    "na",
];

pub(crate) const ORDINAL_ARTICLES: &[&str] = &[
    "el", "la", "del", "al", "su", "este", "esta", "nuestro", "nuestra",
];
pub(crate) const FEMININE_ORDINAL_ARTICLES: &[&str] = &["la", "esta", "nuestra"];

pub(crate) const ORDINAL_NOUNS: &[&str] = &[
    "lugar",
    "puesto",
    "piso",
    "fecha",
    "aniversario",
    "edición",
    "festival",
    "congreso",
    "concurso",
    "encuentro",
    "jornada",
    "bono",
    "año",
    "semestre",
    "trimestre",
    "cuatrimestre",
    "bimestre",
    "nivel",
    "torneo",
    "campeonato",
    "capítulo",
    "lote",
    "premio",
    "etapa",
    "vuelta",
    "ronda",
    "sección",
    "distrito",
    "juzgado",
    "batallón",
    "regimiento",
    "grado",
    "día",
    "semana",
    "período",
    "periodo",
    "ciclo",
    "curso",
    "tiempo",
    "round",
    "foro",
    "seminario",
    "simposio",
    "salón",
    "certamen",
    "convención",
    "cumbre",
    "sesión",
    "división",
    "informe",
];

pub(crate) const MASCULINE_IN_A: &[&str] = &[
    "día", "dia", "mapa", "problema", "sistema", "programa", "tema", "idioma", "clima", "planeta",
    "poema", "dilema", "drama", "esquema", "sofá", "papá", "cometa", "fantasma", "panorama",
    "diagrama", "teorema", "córdoba", "lempira", "balboa",
];

pub(crate) const FEMININE_NOUNS: &[&str] = &[
    "vez",
    "veces",
    "mano",
    "foto",
    "moto",
    "radio",
    "mujer",
    "flor",
    "noche",
    "clase",
    "parte",
    "gente",
    "leche",
    "muerte",
    "suerte",
    "calle",
    "carne",
    "red",
    "voz",
    "luz",
    "paz",
    "ley",
    "piel",
    "fase",
    "base",
    "frase",
    "nube",
    "llave",
    "fuente",
    "mente",
    "torre",
    "tarde",
    "serie",
    "especie",
    "superficie",
    "imagen",
    "orden",
    "edición",
];

pub(crate) const FEMININE_ENDINGS: &[&str] =
    &["a", "ión", "dad", "tad", "tud", "umbre", "sis", "itis"];

pub(crate) const LAWS: &[&str] = &[
    "ley",
    "decreto",
    "legislativo",
    "sentencia",
    "resolución",
    "declaración",
    "orden",
    "acuerdo",
    "circular",
    "reglamento",
    "directiva",
    "constitucionalidad",
    "expediente",
    "norma",
    "instrucción",
];

pub(crate) const DATE_WORDS: &[&str] = &[
    "el",
    "del",
    "al",
    "desde",
    "hasta",
    "día",
    "fecha",
    "lunes",
    "martes",
    "miércoles",
    "jueves",
    "viernes",
    "sábado",
    "domingo",
];

pub(crate) const FRACTION_WORDS: &[&str] = &["de", "del"];
pub(crate) const TIME_WORDS: &[&str] = &["las", "la"];
pub(crate) const YEAR_WORDS: &[&str] = &["en", "de", "del", "desde", "hasta", "año"];

pub(crate) const PRIME_CUES: &[&str] = &[
    "tiempo",
    "carrera",
    "crono",
    "cronómetro",
    "récord",
    "ganador",
    "general",
    "etapa",
    "ventaja",
    "vuelta",
    "minuto",
    "minutos",
    "segundos",
    "maratón",
    "clasificación",
    "podio",
    "corrió",
    "correr",
    "marca",
];

pub(crate) const MINUTE_CUES: &[&str] = &["durante", "pt", "st"];
pub(crate) const HEIGHT_CUES: &[&str] = &["mide", "altura", "estatura", "alto", "alta"];

pub(crate) const PHONE_WORDS: &[&str] = &[
    "al",
    "teléfono",
    "tel",
    "móvil",
    "número",
    "llame",
    "llamar",
    "fax",
    "whatsapp",
    "contacto",
];

pub(crate) const SPORT_WORD_PREFIXES: &[&str] = &[
    "partido",
    "gol",
    "marcador",
    "ganó",
    "ganar",
    "ganaron",
    "venci",
    "vencer",
    "empat",
    "derrot",
    "victoria",
    "triunf",
    "impus",
    "impone",
    "cayó",
    "superó",
    "encuentro",
    "jornada",
    "torneo",
    "liga",
    "selección",
    "canasta",
    "anotación",
    "clasificatoria",
    "duelo",
    "fútbol",
    "resultado",
];

pub(crate) const STOP_WORDS: &[&str] = &[
    "de", "del", "en", "con", "por", "para", "sin", "que", "y", "e", "o", "u", "a", "al", "los",
    "las", "el", "la", "lo", "un", "una", "unos", "unas", "es", "son", "era", "sea", "pero",
    "como", "más", "menos", "hasta", "desde", "entre", "sobre", "contra", "hacia", "tras", "según",
    "durante", "mediante", "cada", "toda", "todas", "todo", "todos", "esta", "estas", "este",
    "estos", "esa", "esas", "ese", "esos", "otra", "otras", "otro", "otros", "nada", "ya", "ahora",
    "cuando", "donde", "mientras", "muy", "casi", "también", "así", "se", "le", "les", "me", "te",
    "nos", "esquina",
];

pub(crate) const ROMAN_NAMES: &[&str] = &[
    "felipe",
    "juan",
    "carlos",
    "alfonso",
    "fernando",
    "isabel",
    "enrique",
    "pedro",
    "jaime",
    "sancho",
    "luis",
    "benedicto",
    "pío",
    "pablo",
    "león",
    "gregorio",
    "clemente",
    "inocencio",
    "eduardo",
    "jorge",
    "guillermo",
    "napoleón",
    "ramsés",
    "juana",
    "maría",
    "catalina",
    "leonor",
    "victoria",
];

pub(crate) const ROMAN_BEFORE: &[&str] = &[
    "capítulo",
    "tomo",
    "libro",
    "acto",
    "título",
    "parte",
    "volumen",
    "temporada",
    "fase",
    "siglo",
    "año",
    "siglos",
    "vaticano",
    "escena",
    "episodio",
    "nivel",
    "número",
    "distrito",
    "región",
    "tipo",
    "clase",
];

pub(crate) const ROMAN_AFTER: &[&str] = &[
    "guerra",
    "congreso",
    "encuentro",
    "festival",
    "edición",
    "jornada",
    "jornadas",
    "bienal",
    "feria",
    "cumbre",
    "conferencia",
    "asamblea",
    "concurso",
    "foro",
    "simposio",
    "seminario",
    "campeonato",
    "olimpiada",
    "república",
    "legislatura",
    "aniversario",
    "centenario",
    "reunión",
    "convención",
    "gira",
    "coloquio",
    "censo",
    "plan",
    "informe",
    "premio",
    "torneo",
    "salón",
    "semana",
    "carrera",
    "marcha",
];

pub(crate) const FEMININE_ROMAN_NAMES: &[&str] =
    &["isabel", "juana", "maría", "catalina", "leonor", "victoria"];

pub(crate) const FEMININE_ROMAN_NOUNS: &[&str] = &[
    "guerra",
    "edición",
    "jornada",
    "jornadas",
    "bienal",
    "feria",
    "cumbre",
    "conferencia",
    "asamblea",
    "olimpiada",
    "república",
    "legislatura",
    "reunión",
    "convención",
    "gira",
    "semana",
    "carrera",
    "marcha",
];

/// Spanish names for ASCII letters when spelling out acronyms.
pub(crate) fn spanish_letter_name(c: char) -> Option<&'static str> {
    match c {
        'A' => Some("a"),
        'B' => Some("be"),
        'C' => Some("ce"),
        'D' => Some("de"),
        'E' => Some("e"),
        'F' => Some("efe"),
        'G' => Some("ge"),
        'H' => Some("hache"),
        'I' => Some("i"),
        'J' => Some("jota"),
        'K' => Some("ka"),
        'L' => Some("ele"),
        'M' => Some("eme"),
        'N' => Some("ene"),
        'O' => Some("o"),
        'P' => Some("pe"),
        'Q' => Some("cu"),
        'R' => Some("erre"),
        'S' => Some("ese"),
        'T' => Some("te"),
        'U' => Some("u"),
        'V' => Some("uve"),
        'W' => Some("uve doble"),
        'X' => Some("equis"),
        'Y' => Some("i griega"),
        'Z' => Some("zeta"),
        _ => None,
    }
}

/// Curated uppercase acronyms spelled out in Spanish even when they contain vowels.
pub(crate) const SPELLED_ACRONYMS: &[&str] = &[
    "USB", "CPU", "GPU", "API", "URL", "CLI", "GUI", "RAM", "ROM", "SSD", "HDD", "LED", "LCD",
    "NFC", "LTE", "PDF", "GPS", "HTML", "HTTP", "HTTPS", "SMS", "SSL", "SQL", "FTP", "PNG", "JPG",
    "SVG", "TXT", "XML", "CSV", "DNS", "VPN", "TCP", "UDP", "TLS", "PHP", "CSS", "TV", "DVD",
    "DNI", "ONG", "PIB",
];

/// Uppercase abbreviations/codes that must NOT be spelled out by the consonant-only acronym rule.
pub(crate) const ACRONYM_EXCLUSIONS: &[&str] = &[
    "PT", "ST", "GMT", "UTC", "CST", "MST", "PST", "EDT", "PDT", "CET", "CEST", "EST", "SR", "DR",
    "VS", "KM", "KG", "MG", "ML", "CM", "MM", "GB", "MB", "KB", "TB", "HZ", "KW", "MP", "HP", "BC",
    "DC", "BS", "RD", "FR", "KR", "MK", "CL", "BR", "GT", "CR", "HN", "NI", "PA", "MX", "CZ", "PL",
    "CH", "HK", "TT", "AW", "TB", "MB", "KB", "GB",
];
