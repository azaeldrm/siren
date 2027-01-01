//! Static English lookup tables for normalization.

pub(crate) const ONES: [&str; 20] = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
];

pub(crate) const TENS: [&str; 10] = [
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
];

pub(crate) const SCALE_WORDS: &[(u64, &str)] = &[
    (1_000_000_000_000_000_000, "quintillion"),
    (1_000_000_000_000_000, "quadrillion"),
    (1_000_000_000_000, "trillion"),
    (1_000_000_000, "billion"),
    (1_000_000, "million"),
    (1_000, "thousand"),
];

pub(crate) const GROUP_SCALES: &[&str] = &[
    "thousand",
    "million",
    "billion",
    "trillion",
    "quadrillion",
    "quintillion",
    "sextillion",
    "septillion",
];

pub(crate) const MONTHS: &[&str] = &[
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];

pub(crate) fn irregular_ordinal(word: &str) -> Option<&'static str> {
    match word {
        "one" => Some("first"),
        "two" => Some("second"),
        "three" => Some("third"),
        "five" => Some("fifth"),
        "eight" => Some("eighth"),
        "nine" => Some("ninth"),
        "twelve" => Some("twelfth"),
        _ => None,
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Forms {
    pub one: &'static str,
    pub many: &'static str,
}

pub(crate) const CURRENCIES: &[(&str, Forms)] = &[
    (
        "$",
        Forms {
            one: "dollar",
            many: "dollars",
        },
    ),
    (
        "\u{20AC}",
        Forms {
            one: "euro",
            many: "euros",
        },
    ),
    (
        "\u{00A3}",
        Forms {
            one: "pound",
            many: "pounds",
        },
    ),
    (
        "\u{00A5}",
        Forms {
            one: "yen",
            many: "yen",
        },
    ),
    (
        "\u{20A9}",
        Forms {
            one: "won",
            many: "won",
        },
    ),
    (
        "US$",
        Forms {
            one: "US dollar",
            many: "US dollars",
        },
    ),
    (
        "$US",
        Forms {
            one: "US dollar",
            many: "US dollars",
        },
    ),
    (
        "C$",
        Forms {
            one: "Canadian dollar",
            many: "Canadian dollars",
        },
    ),
    (
        "A$",
        Forms {
            one: "Australian dollar",
            many: "Australian dollars",
        },
    ),
    (
        "AU$",
        Forms {
            one: "Australian dollar",
            many: "Australian dollars",
        },
    ),
    (
        "NZ$",
        Forms {
            one: "New Zealand dollar",
            many: "New Zealand dollars",
        },
    ),
    (
        "S$",
        Forms {
            one: "Singapore dollar",
            many: "Singapore dollars",
        },
    ),
    (
        "HK$",
        Forms {
            one: "Hong Kong dollar",
            many: "Hong Kong dollars",
        },
    ),
    (
        "\u{20B9}",
        Forms {
            one: "rupee",
            many: "rupees",
        },
    ),
    (
        "Rs.",
        Forms {
            one: "rupee",
            many: "rupees",
        },
    ),
    (
        "Rs",
        Forms {
            one: "rupee",
            many: "rupees",
        },
    ),
    (
        "\u{20A6}",
        Forms {
            one: "naira",
            many: "naira",
        },
    ),
    (
        "\u{20B1}",
        Forms {
            one: "peso",
            many: "pesos",
        },
    ),
    (
        "Dh",
        Forms {
            one: "dirham",
            many: "dirhams",
        },
    ),
    (
        "EUR",
        Forms {
            one: "euro",
            many: "euros",
        },
    ),
    (
        "USD",
        Forms {
            one: "US dollar",
            many: "US dollars",
        },
    ),
    (
        "GBP",
        Forms {
            one: "pound",
            many: "pounds",
        },
    ),
    (
        "PLN",
        Forms {
            one: "zloty",
            many: "zlotys",
        },
    ),
    (
        "CHF",
        Forms {
            one: "Swiss franc",
            many: "Swiss francs",
        },
    ),
    (
        "CZK",
        Forms {
            one: "Czech koruna",
            many: "Czech korunas",
        },
    ),
];

pub(crate) const CURRENCY_KEYS: &[&str] = &[
    "$", "\u{20AC}", "\u{00A3}", "\u{00A5}", "\u{20A9}", "US$", "$US", "C$", "A$", "AU$", "NZ$",
    "S$", "HK$", "\u{20B9}", "Rs.", "Rs", "\u{20A6}", "\u{20B1}", "Dh", "EUR", "USD", "GBP", "PLN",
    "CHF", "CZK",
];

pub(crate) const PREFIX_CURRENCY_KEYS: &[&str] = &[
    "$", "\u{20AC}", "\u{00A3}", "\u{00A5}", "\u{20A9}", "US$", "$US", "C$", "A$", "AU$", "NZ$",
    "S$", "HK$", "\u{20B9}", "Rs.", "\u{20A6}", "\u{20B1}", "EUR", "USD", "GBP", "PLN", "CHF",
    "CZK",
];

pub(crate) fn lookup_currency(key: &str) -> Option<Forms> {
    CURRENCIES.iter().find(|(k, _)| *k == key).map(|(_, v)| *v)
}

pub(crate) fn lookup_cents(key: &str) -> Option<Forms> {
    match key {
        "$" | "\u{20AC}" | "US$" | "$US" | "C$" | "A$" | "AU$" | "NZ$" | "S$" | "HK$" | "EUR"
        | "USD" => Some(Forms {
            one: "cent",
            many: "cents",
        }),
        "\u{00A3}" | "GBP" => Some(Forms {
            one: "penny",
            many: "pence",
        }),
        _ => None,
    }
}

pub(crate) const PER_UNITS: &[(&str, &str)] = &[
    ("mo", "month"),
    ("month", "month"),
    ("yr", "year"),
    ("year", "year"),
    ("wk", "week"),
    ("week", "week"),
    ("d", "day"),
    ("day", "day"),
    ("hr", "hour"),
    ("h", "hour"),
    ("hour", "hour"),
    ("min", "minute"),
    ("kg", "kilogram"),
    ("lb", "pound"),
    ("g", "gram"),
    ("person", "person"),
    ("night", "night"),
    ("share", "share"),
    ("barrel", "barrel"),
    ("bbl", "barrel"),
    ("oz", "ounce"),
    ("ton", "ton"),
    ("tonne", "tonne"),
    ("gallon", "gallon"),
    ("kWh", "kilowatt-hour"),
    ("MWh", "megawatt-hour"),
    ("s", "second"),
    ("sec", "second"),
    ("t", "ton"),
    ("ha", "hectare"),
    ("dL", "deciliter"),
];

pub(crate) const PER_KEYS: &[&str] = &[
    "mo", "month", "yr", "year", "wk", "week", "d", "day", "hr", "h", "hour", "min", "kg", "lb",
    "g", "person", "night", "share", "barrel", "bbl", "oz", "ton", "tonne", "gallon", "kWh", "MWh",
    "s", "sec", "t", "ha", "dL",
];

pub(crate) fn lookup_per(key: &str) -> Option<&'static str> {
    PER_UNITS.iter().find(|(k, _)| *k == key).map(|(_, v)| *v)
}

pub(crate) const SCALE_KEYS: &[&str] = &[
    "thousand", "million", "billion", "trillion", "k", "K", "M", "bn", "Million", "Billion",
    "Trillion", "b", "B", "m", "mn", "tn", "mln",
];

pub(crate) fn lookup_scale(key: &str) -> Option<&'static str> {
    match key {
        "thousand" | "k" | "K" => Some("thousand"),
        "million" | "Million" | "M" | "m" | "mn" | "mln" => Some("million"),
        "billion" | "Billion" | "bn" | "b" | "B" => Some("billion"),
        "trillion" | "Trillion" | "tn" => Some("trillion"),
        _ => None,
    }
}

pub(crate) const UNITS: &[(&str, Forms)] = &[
    (
        "km",
        Forms {
            one: "kilometer",
            many: "kilometers",
        },
    ),
    (
        "m",
        Forms {
            one: "meter",
            many: "meters",
        },
    ),
    (
        "cm",
        Forms {
            one: "centimeter",
            many: "centimeters",
        },
    ),
    (
        "mm",
        Forms {
            one: "millimeter",
            many: "millimeters",
        },
    ),
    (
        "nm",
        Forms {
            one: "nanometer",
            many: "nanometers",
        },
    ),
    (
        "m\u{00B2}",
        Forms {
            one: "square meter",
            many: "square meters",
        },
    ),
    (
        "km\u{00B2}",
        Forms {
            one: "square kilometer",
            many: "square kilometers",
        },
    ),
    (
        "m\u{00B3}",
        Forms {
            one: "cubic meter",
            many: "cubic meters",
        },
    ),
    (
        "kg",
        Forms {
            one: "kilogram",
            many: "kilograms",
        },
    ),
    (
        "g",
        Forms {
            one: "gram",
            many: "grams",
        },
    ),
    (
        "mg",
        Forms {
            one: "milligram",
            many: "milligrams",
        },
    ),
    (
        "lb",
        Forms {
            one: "pound",
            many: "pounds",
        },
    ),
    (
        "lbs",
        Forms {
            one: "pound",
            many: "pounds",
        },
    ),
    (
        "oz",
        Forms {
            one: "ounce",
            many: "ounces",
        },
    ),
    (
        "ft",
        Forms {
            one: "foot",
            many: "feet",
        },
    ),
    (
        "l",
        Forms {
            one: "liter",
            many: "liters",
        },
    ),
    (
        "L",
        Forms {
            one: "liter",
            many: "liters",
        },
    ),
    (
        "ml",
        Forms {
            one: "milliliter",
            many: "milliliters",
        },
    ),
    (
        "mL",
        Forms {
            one: "milliliter",
            many: "milliliters",
        },
    ),
    (
        "TB",
        Forms {
            one: "terabyte",
            many: "terabytes",
        },
    ),
    (
        "GB",
        Forms {
            one: "gigabyte",
            many: "gigabytes",
        },
    ),
    (
        "MB",
        Forms {
            one: "megabyte",
            many: "megabytes",
        },
    ),
    (
        "KB",
        Forms {
            one: "kilobyte",
            many: "kilobytes",
        },
    ),
    (
        "kB",
        Forms {
            one: "kilobyte",
            many: "kilobytes",
        },
    ),
    (
        "Hz",
        Forms {
            one: "hertz",
            many: "hertz",
        },
    ),
    (
        "kHz",
        Forms {
            one: "kilohertz",
            many: "kilohertz",
        },
    ),
    (
        "MHz",
        Forms {
            one: "megahertz",
            many: "megahertz",
        },
    ),
    (
        "GHz",
        Forms {
            one: "gigahertz",
            many: "gigahertz",
        },
    ),
    (
        "W",
        Forms {
            one: "watt",
            many: "watts",
        },
    ),
    (
        "kW",
        Forms {
            one: "kilowatt",
            many: "kilowatts",
        },
    ),
    (
        "kWh",
        Forms {
            one: "kilowatt-hour",
            many: "kilowatt-hours",
        },
    ),
    (
        "V",
        Forms {
            one: "volt",
            many: "volts",
        },
    ),
    (
        "mph",
        Forms {
            one: "mile per hour",
            many: "miles per hour",
        },
    ),
    (
        "km/h",
        Forms {
            one: "kilometer per hour",
            many: "kilometers per hour",
        },
    ),
    (
        "\u{00B0}C",
        Forms {
            one: "degree Celsius",
            many: "degrees Celsius",
        },
    ),
    (
        "\u{00B0}F",
        Forms {
            one: "degree Fahrenheit",
            many: "degrees Fahrenheit",
        },
    ),
    (
        "\u{00B0}",
        Forms {
            one: "degree",
            many: "degrees",
        },
    ),
    (
        "\u{2033}",
        Forms {
            one: "inch",
            many: "inches",
        },
    ),
    (
        "m2",
        Forms {
            one: "square meter",
            many: "square meters",
        },
    ),
    (
        "km2",
        Forms {
            one: "square kilometer",
            many: "square kilometers",
        },
    ),
    (
        "cm2",
        Forms {
            one: "square centimeter",
            many: "square centimeters",
        },
    ),
    (
        "cm\u{00B2}",
        Forms {
            one: "square centimeter",
            many: "square centimeters",
        },
    ),
    (
        "mm\u{00B2}",
        Forms {
            one: "square millimeter",
            many: "square millimeters",
        },
    ),
    (
        "m3",
        Forms {
            one: "cubic meter",
            many: "cubic meters",
        },
    ),
    (
        "cm3",
        Forms {
            one: "cubic centimeter",
            many: "cubic centimeters",
        },
    ),
    (
        "cm\u{00B3}",
        Forms {
            one: "cubic centimeter",
            many: "cubic centimeters",
        },
    ),
    (
        "km\u{00B3}",
        Forms {
            one: "cubic kilometer",
            many: "cubic kilometers",
        },
    ),
    (
        "cc",
        Forms {
            one: "cubic centimeter",
            many: "cubic centimeters",
        },
    ),
    (
        "\u{03BC}m",
        Forms {
            one: "micrometer",
            many: "micrometers",
        },
    ),
    (
        "\u{00B5}m",
        Forms {
            one: "micrometer",
            many: "micrometers",
        },
    ),
    (
        "Mbps",
        Forms {
            one: "megabit per second",
            many: "megabits per second",
        },
    ),
    (
        "mbps",
        Forms {
            one: "megabit per second",
            many: "megabits per second",
        },
    ),
    (
        "Gbps",
        Forms {
            one: "gigabit per second",
            many: "gigabits per second",
        },
    ),
    (
        "kbps",
        Forms {
            one: "kilobit per second",
            many: "kilobits per second",
        },
    ),
    (
        "KG",
        Forms {
            one: "kilogram",
            many: "kilograms",
        },
    ),
    (
        "Kg",
        Forms {
            one: "kilogram",
            many: "kilograms",
        },
    ),
    (
        "C",
        Forms {
            one: "degree Celsius",
            many: "degrees Celsius",
        },
    ),
    (
        "\u{2103}",
        Forms {
            one: "degree Celsius",
            many: "degrees Celsius",
        },
    ),
    (
        "\u{2109}",
        Forms {
            one: "degree Fahrenheit",
            many: "degrees Fahrenheit",
        },
    ),
    (
        "hr",
        Forms {
            one: "hour",
            many: "hours",
        },
    ),
    (
        "min",
        Forms {
            one: "minute",
            many: "minutes",
        },
    ),
    (
        "mins",
        Forms {
            one: "minute",
            many: "minutes",
        },
    ),
    (
        "sq ft",
        Forms {
            one: "square foot",
            many: "square feet",
        },
    ),
    (
        "Sq. ft.",
        Forms {
            one: "square foot",
            many: "square feet",
        },
    ),
    (
        "sq. ft.",
        Forms {
            one: "square foot",
            many: "square feet",
        },
    ),
    (
        "sq m",
        Forms {
            one: "square meter",
            many: "square meters",
        },
    ),
    (
        "SF",
        Forms {
            one: "square foot",
            many: "square feet",
        },
    ),
    (
        "pc",
        Forms {
            one: "percent",
            many: "percent",
        },
    ),
    (
        "bhp",
        Forms {
            one: "brake horsepower",
            many: "brake horsepower",
        },
    ),
    (
        "mAh",
        Forms {
            one: "milliamp-hour",
            many: "milliamp-hours",
        },
    ),
    (
        "MeV",
        Forms {
            one: "mega electron volt",
            many: "mega electron volts",
        },
    ),
    (
        "ms",
        Forms {
            one: "millisecond",
            many: "milliseconds",
        },
    ),
    (
        "tbsp",
        Forms {
            one: "tablespoon",
            many: "tablespoons",
        },
    ),
    (
        "tsp",
        Forms {
            one: "teaspoon",
            many: "teaspoons",
        },
    ),
    (
        "ha",
        Forms {
            one: "hectare",
            many: "hectares",
        },
    ),
    (
        "bpd",
        Forms {
            one: "barrel per day",
            many: "barrels per day",
        },
    ),
    (
        "yrs",
        Forms {
            one: "year",
            many: "years",
        },
    ),
    (
        "\u{33A1}",
        Forms {
            one: "square meter",
            many: "square meters",
        },
    ),
];

pub(crate) const INCH_FORMS: Forms = Forms {
    one: "inch",
    many: "inches",
};

pub(crate) const MULTI_CHAR_UNIT_KEYS: &[&str] = &[
    "km",
    "cm",
    "mm",
    "nm",
    "m\u{00B2}",
    "km\u{00B2}",
    "m\u{00B3}",
    "kg",
    "mg",
    "lb",
    "lbs",
    "oz",
    "ft",
    "ml",
    "mL",
    "TB",
    "GB",
    "MB",
    "KB",
    "kB",
    "Hz",
    "kHz",
    "MHz",
    "GHz",
    "kW",
    "kWh",
    "mph",
    "km/h",
    "\u{00B0}C",
    "\u{00B0}F",
    "m2",
    "km2",
    "cm2",
    "cm\u{00B2}",
    "mm\u{00B2}",
    "m3",
    "cm3",
    "cm\u{00B3}",
    "km\u{00B3}",
    "cc",
    "\u{03BC}m",
    "\u{00B5}m",
    "Mbps",
    "mbps",
    "Gbps",
    "kbps",
    "KG",
    "Kg",
    "hr",
    "min",
    "mins",
    "sq ft",
    "Sq. ft.",
    "sq. ft.",
    "sq m",
    "SF",
    "pc",
    "bhp",
    "mAh",
    "MeV",
    "ms",
    "tbsp",
    "tsp",
    "ha",
    "bpd",
    "yrs",
];

pub(crate) const ALL_UNIT_KEYS: &[&str] = &[
    "km",
    "m",
    "cm",
    "mm",
    "nm",
    "m\u{00B2}",
    "km\u{00B2}",
    "m\u{00B3}",
    "kg",
    "g",
    "mg",
    "lb",
    "lbs",
    "oz",
    "ft",
    "l",
    "L",
    "ml",
    "mL",
    "TB",
    "GB",
    "MB",
    "KB",
    "kB",
    "Hz",
    "kHz",
    "MHz",
    "GHz",
    "W",
    "kW",
    "kWh",
    "V",
    "mph",
    "km/h",
    "\u{00B0}C",
    "\u{00B0}F",
    "\u{00B0}",
    "\u{2033}",
    "m2",
    "km2",
    "cm2",
    "cm\u{00B2}",
    "mm\u{00B2}",
    "m3",
    "cm3",
    "cm\u{00B3}",
    "km\u{00B3}",
    "cc",
    "\u{03BC}m",
    "\u{00B5}m",
    "Mbps",
    "mbps",
    "Gbps",
    "kbps",
    "KG",
    "Kg",
    "C",
    "\u{2103}",
    "\u{2109}",
    "hr",
    "min",
    "mins",
    "sq ft",
    "Sq. ft.",
    "sq. ft.",
    "sq m",
    "SF",
    "pc",
    "bhp",
    "mAh",
    "MeV",
    "ms",
    "tbsp",
    "tsp",
    "ha",
    "bpd",
    "yrs",
    "\u{33A1}",
];

pub(crate) const SINGLE_UPPER_UNIT_KEYS: &[&str] = &["L", "W", "V", "C"];

pub(crate) const NON_SINGLE_UPPER_UNIT_KEYS: &[&str] = &[
    "km",
    "m",
    "cm",
    "mm",
    "nm",
    "m\u{00B2}",
    "km\u{00B2}",
    "m\u{00B3}",
    "kg",
    "g",
    "mg",
    "lb",
    "lbs",
    "oz",
    "ft",
    "l",
    "ml",
    "mL",
    "TB",
    "GB",
    "MB",
    "KB",
    "kB",
    "Hz",
    "kHz",
    "MHz",
    "GHz",
    "kW",
    "kWh",
    "mph",
    "km/h",
    "\u{00B0}C",
    "\u{00B0}F",
    "\u{00B0}",
    "\u{2033}",
    "m2",
    "km2",
    "cm2",
    "cm\u{00B2}",
    "mm\u{00B2}",
    "m3",
    "cm3",
    "cm\u{00B3}",
    "km\u{00B3}",
    "cc",
    "\u{03BC}m",
    "\u{00B5}m",
    "Mbps",
    "mbps",
    "Gbps",
    "kbps",
    "KG",
    "Kg",
    "\u{2103}",
    "\u{2109}",
    "hr",
    "min",
    "mins",
    "sq ft",
    "Sq. ft.",
    "sq. ft.",
    "sq m",
    "SF",
    "pc",
    "bhp",
    "mAh",
    "MeV",
    "ms",
    "tbsp",
    "tsp",
    "ha",
    "bpd",
    "yrs",
    "\u{33A1}",
];

pub(crate) fn lookup_unit(key: &str) -> Option<Forms> {
    if key == "\"" {
        return Some(INCH_FORMS);
    }
    UNITS.iter().find(|(k, _)| *k == key).map(|(_, v)| *v)
}

pub(crate) const TIME_SUFFIXES: &[&str] = &[
    "a.m.", "p.m.", "a.m", "p.m", "am.", "pm.", "am", "pm", "AM", "PM", "EST", "EDT", "CST", "CDT",
    "MST", "MDT", "PST", "PDT", "GMT", "UTC",
];

pub(crate) const ORDINAL_SUFFIXES: &[&str] = &["st", "nd", "rd", "th"];

pub(crate) const DECADE_SUFFIXES: &[&str] = &["s"];

pub(crate) const CURRENCY_SIGNS: &[char] = &[
    '$', '\u{00A3}', '\u{20AC}', '\u{00A5}', '\u{20B9}', '\u{20BD}', '\u{20A9}', '\u{20BA}',
    '\u{20AA}', '\u{20AB}', '\u{0E3F}', '\u{20B4}', '\u{20A6}', '\u{20B1}', '\u{00A2}',
];

pub(crate) const CURRENCY_ISO_CODES: &[&str] = &[
    "EUR", "USD", "GBP", "PLN", "CHF", "CZK", "JPY", "CNY", "INR", "RUB", "SEK", "NOK", "DKK",
    "HUF", "CAD", "AUD", "BRL", "MXN",
];

pub(crate) const TIME_ZONES: &[&str] = &["GMT", "UTC"];

pub(crate) fn named_fraction(num: u64, den: u64) -> Option<&'static str> {
    match (num, den) {
        (1, 2) => Some("one half"),
        (1, 3) => Some("one third"),
        (2, 3) => Some("two thirds"),
        (1, 4) => Some("one quarter"),
        (3, 4) => Some("three quarters"),
        _ => None,
    }
}

pub(crate) fn is_spelling_word(w: &str) -> bool {
    matches!(
        w,
        "pin" | "otp" | "code" | "passcode" | "password" | "cvv" | "cvc" | "zip"
    )
}

pub(crate) fn is_range_word(w: &str) -> bool {
    matches!(w, "aged" | "ages" | "sizes" | "between")
}

pub(crate) fn is_month_word(w: &str) -> bool {
    matches!(
        w,
        "january"
            | "february"
            | "march"
            | "april"
            | "may"
            | "june"
            | "july"
            | "august"
            | "september"
            | "october"
            | "november"
            | "december"
            | "jan"
            | "feb"
            | "mar"
            | "apr"
            | "jun"
            | "jul"
            | "aug"
            | "sep"
            | "sept"
            | "oct"
            | "nov"
            | "dec"
    )
}

pub(crate) fn is_era(w: &str) -> bool {
    matches!(
        w,
        "ad" | "a.d"
            | "a.d."
            | "bc"
            | "b.c"
            | "b.c."
            | "bce"
            | "b.c.e"
            | "b.c.e."
            | "ce"
            | "c.e"
            | "c.e."
    )
}

pub(crate) fn is_year_cue(w: &str) -> bool {
    matches!(
        w,
        "in" | "of"
            | "since"
            | "from"
            | "by"
            | "until"
            | "till"
            | "circa"
            | "year"
            | "the"
            | "during"
            | "before"
            | "after"
            | "early"
            | "late"
            | "mid"
    )
}

pub(crate) fn is_irregular_plural(w: &str) -> bool {
    matches!(
        w,
        "people" | "children" | "men" | "women" | "feet" | "persons"
    )
}

pub(crate) fn is_time_word(w: &str) -> bool {
    matches!(
        w,
        "at" | "from"
            | "until"
            | "till"
            | "to"
            | "by"
            | "around"
            | "about"
            | "before"
            | "after"
            | "since"
            | "between"
            | "and"
            | "is"
            | "it's"
            | "or"
    )
}

pub(crate) fn is_amount_word(w: &str) -> bool {
    matches!(w, "times" | "percent")
}

pub(crate) fn is_stop_word(w: &str) -> bool {
    matches!(
        w,
        "a" | "an"
            | "the"
            | "and"
            | "or"
            | "but"
            | "nor"
            | "in"
            | "on"
            | "at"
            | "to"
            | "for"
            | "of"
            | "per"
            | "with"
            | "from"
            | "by"
            | "into"
            | "than"
            | "more"
            | "less"
            | "each"
            | "every"
            | "is"
            | "are"
            | "was"
            | "were"
            | "be"
            | "been"
            | "will"
            | "would"
            | "can"
            | "could"
            | "should"
            | "may"
            | "might"
            | "must"
            | "plus"
            | "minus"
            | "times"
            | "anyway"
            | "now"
            | "then"
            | "so"
            | "that"
            | "this"
            | "these"
            | "those"
            | "it"
            | "if"
            | "when"
            | "which"
            | "who"
            | "what"
            | "where"
            | "why"
            | "how"
            | "you"
            | "i"
            | "we"
            | "they"
            | "he"
            | "she"
            | "as"
            | "up"
            | "down"
            | "off"
            | "out"
            | "over"
            | "under"
            | "about"
            | "around"
            | "after"
            | "before"
            | "back"
            | "away"
            | "ago"
            | "versus"
            | "vs"
            | "too"
            | "also"
            | "only"
            | "just"
            | "even"
            | "still"
            | "yet"
            | "already"
            | "not"
            | "no"
            | "there"
            | "here"
            | "all"
            | "both"
            | "while"
            | "because"
            | "since"
            | "until"
            | "though"
            | "although"
            | "unless"
            | "has"
            | "have"
            | "had"
            | "do"
            | "does"
            | "did"
            | "get"
            | "got"
            | "instead"
            | "worth"
            | "today"
            | "tomorrow"
            | "tonight"
            | "outside"
            | "inside"
            | "apart"
            | "ahead"
            | "behind"
            | "above"
            | "below"
            | "long"
            | "wide"
            | "high"
            | "tall"
            | "deep"
            | "old"
            | "later"
            | "earlier"
            | "overall"
            | "last"
            | "next"
            | "thick"
            | "thin"
            | "far"
            | "near"
            | "nearby"
            | "north"
            | "south"
            | "east"
            | "west"
            | "northwest"
            | "northeast"
            | "southwest"
            | "southeast"
            | "upfront"
            | "worldwide"
            | "pa"
            | "apiece"
            | "total"
            | "made"
            | "paid"
            | "spent"
            | "lost"
            | "won"
            | "left"
            | "raised"
    )
}

pub(crate) fn is_roman_name(w: &str) -> bool {
    matches!(
        w,
        "henry"
            | "francis"
            | "edward"
            | "george"
            | "william"
            | "richard"
            | "charles"
            | "james"
            | "elizabeth"
            | "mary"
            | "victoria"
            | "anne"
            | "john"
            | "paul"
            | "benedict"
            | "leo"
            | "pius"
            | "gregory"
            | "clement"
            | "innocent"
            | "louis"
            | "philip"
            | "frederick"
            | "alexander"
            | "nicholas"
            | "peter"
            | "ivan"
            | "catherine"
            | "napoleon"
            | "ferdinand"
            | "alfonso"
            | "carlos"
            | "felipe"
            | "wilhelm"
            | "ludwig"
            | "constantine"
            | "ramesses"
    )
}

pub(crate) fn is_roman_before(w: &str) -> bool {
    matches!(
        w,
        "chapter"
            | "part"
            | "volume"
            | "book"
            | "act"
            | "scene"
            | "section"
            | "article"
            | "appendix"
            | "phase"
            | "stage"
            | "level"
            | "war"
            | "season"
            | "episode"
            | "bowl"
            | "vatican"
            | "type"
            | "class"
            | "grade"
            | "category"
            | "tier"
            | "mark"
    )
}

pub(crate) fn is_roman_after(w: &str) -> bool {
    matches!(w, "century" | "centuries" | "millennium")
}

pub(crate) const US_STATES: &[(&str, &str)] = &[
    ("AL", "Alabama"),
    ("AK", "Alaska"),
    ("AZ", "Arizona"),
    ("AR", "Arkansas"),
    ("CA", "California"),
    ("CO", "Colorado"),
    ("CT", "Connecticut"),
    ("DE", "Delaware"),
    ("FL", "Florida"),
    ("GA", "Georgia"),
    ("HI", "Hawaii"),
    ("ID", "Idaho"),
    ("IL", "Illinois"),
    ("IN", "Indiana"),
    ("IA", "Iowa"),
    ("KS", "Kansas"),
    ("KY", "Kentucky"),
    ("LA", "Louisiana"),
    ("ME", "Maine"),
    ("MD", "Maryland"),
    ("MA", "Massachusetts"),
    ("MI", "Michigan"),
    ("MN", "Minnesota"),
    ("MS", "Mississippi"),
    ("MO", "Missouri"),
    ("MT", "Montana"),
    ("NE", "Nebraska"),
    ("NV", "Nevada"),
    ("NH", "New Hampshire"),
    ("NJ", "New Jersey"),
    ("NM", "New Mexico"),
    ("NY", "New York"),
    ("NC", "North Carolina"),
    ("ND", "North Dakota"),
    ("OH", "Ohio"),
    ("OK", "Oklahoma"),
    ("OR", "Oregon"),
    ("PA", "Pennsylvania"),
    ("RI", "Rhode Island"),
    ("SC", "South Carolina"),
    ("SD", "South Dakota"),
    ("TN", "Tennessee"),
    ("TX", "Texas"),
    ("UT", "Utah"),
    ("VT", "Vermont"),
    ("VA", "Virginia"),
    ("WA", "Washington"),
    ("WV", "West Virginia"),
    ("WI", "Wisconsin"),
    ("WY", "Wyoming"),
    ("DC", "D C"),
];

pub(crate) const STREET_TYPES: &[(&str, &str)] = &[
    ("Ave", "Avenue"),
    ("Blvd", "Boulevard"),
    ("Rd", "Road"),
    ("Ct", "Court"),
    ("Ln", "Lane"),
    ("Pkwy", "Parkway"),
    ("Hwy", "Highway"),
    ("hwy", "Highway"),
    ("Expy", "Expressway"),
    ("Dr", "Drive"),
    ("St", "Street"),
    ("st", "Street"),
    ("Pl", "Place"),
    ("Sq", "Square"),
    ("Ter", "Terrace"),
];

pub(crate) const DIRECTIONS: &[(&str, &str)] = &[
    ("N", "North"),
    ("S", "South"),
    ("E", "East"),
    ("W", "West"),
    ("NE", "Northeast"),
    ("NW", "Northwest"),
    ("SE", "Southeast"),
    ("SW", "Southwest"),
];

pub(crate) const MONTH_ABBREVIATIONS: &[(&str, &str)] = &[
    ("Jan", "January"),
    ("Feb", "February"),
    ("Mar", "March"),
    ("Apr", "April"),
    ("Jun", "June"),
    ("Jul", "July"),
    ("Aug", "August"),
    ("Sep", "September"),
    ("Sept", "September"),
    ("Oct", "October"),
    ("Nov", "November"),
    ("Dec", "December"),
];

pub(crate) fn lookup_html_entity(name: &str) -> Option<&'static str> {
    match name {
        "amp" => Some("&"),
        "lt" => Some("<"),
        "gt" => Some(">"),
        "quot" => Some("\""),
        "apos" => Some("'"),
        "nbsp" => Some(" "),
        "ndash" | "mdash" => Some("-"),
        "hellip" => Some("..."),
        "laquo" | "raquo" | "ldquo" | "rdquo" | "bdquo" => Some("\""),
        "lsquo" | "rsquo" => Some("'"),
        "euro" => Some("\u{20AC}"),
        "pound" => Some("\u{00A3}"),
        "yen" => Some("\u{00A5}"),
        "cent" => Some("\u{00A2}"),
        "deg" => Some("\u{00B0}"),
        "sup1" => Some("\u{00B9}"),
        "sup2" => Some("\u{00B2}"),
        "sup3" => Some("\u{00B3}"),
        "middot" => Some("\u{00B7}"),
        "times" => Some("\u{00D7}"),
        "divide" => Some("\u{00F7}"),
        "plusmn" => Some("\u{00B1}"),
        "frac12" => Some("1/2"),
        "frac14" => Some("1/4"),
        "frac34" => Some("3/4"),
        "copy" => Some("\u{00A9}"),
        "reg" => Some("\u{00AE}"),
        "trade" => Some("\u{2122}"),
        "sect" => Some("\u{00A7}"),
        "para" => Some("\u{00B6}"),
        "ordm" => Some("\u{00BA}"),
        "ordf" => Some("\u{00AA}"),
        "iexcl" => Some("\u{00A1}"),
        "iquest" => Some("\u{00BF}"),
        "szlig" => Some("\u{00DF}"),
        "ccedil" => Some("\u{00E7}"),
        "Ccedil" => Some("\u{00C7}"),
        "aelig" => Some("\u{00E6}"),
        "AElig" => Some("\u{00C6}"),
        "oslash" => Some("\u{00F8}"),
        "Oslash" => Some("\u{00D8}"),
        "aring" => Some("\u{00E5}"),
        "Aring" => Some("\u{00C5}"),
        "oelig" => Some("\u{0153}"),
        "OElig" => Some("\u{0152}"),
        "eth" => Some("\u{00F0}"),
        "thorn" => Some("\u{00FE}"),
        "Aacute" => Some("\u{00C1}"),
        "Agrave" => Some("\u{00C0}"),
        "Acirc" => Some("\u{00C2}"),
        "Auml" => Some("\u{00C4}"),
        "Atilde" => Some("\u{00C3}"),
        "Eacute" => Some("\u{00C9}"),
        "Egrave" => Some("\u{00C8}"),
        "Ecirc" => Some("\u{00CA}"),
        "Euml" => Some("\u{00CB}"),
        "Iacute" => Some("\u{00CD}"),
        "Igrave" => Some("\u{00CC}"),
        "Icirc" => Some("\u{00CE}"),
        "Iuml" => Some("\u{00CF}"),
        "Oacute" => Some("\u{00D3}"),
        "Ograve" => Some("\u{00D2}"),
        "Ocirc" => Some("\u{00D4}"),
        "Ouml" => Some("\u{00D6}"),
        "Otilde" => Some("\u{00D5}"),
        "Uacute" => Some("\u{00DA}"),
        "Ugrave" => Some("\u{00D9}"),
        "Ucirc" => Some("\u{00DB}"),
        "Uuml" => Some("\u{00DC}"),
        "aacute" => Some("\u{00E1}"),
        "agrave" => Some("\u{00E0}"),
        "acirc" => Some("\u{00E2}"),
        "auml" => Some("\u{00E4}"),
        "atilde" => Some("\u{00E3}"),
        "eacute" => Some("\u{00E9}"),
        "egrave" => Some("\u{00E8}"),
        "ecirc" => Some("\u{00EA}"),
        "euml" => Some("\u{00EB}"),
        "iacute" => Some("\u{00ED}"),
        "igrave" => Some("\u{00EC}"),
        "icirc" => Some("\u{00EE}"),
        "iuml" => Some("\u{00EF}"),
        "oacute" => Some("\u{00F3}"),
        "ograve" => Some("\u{00F2}"),
        "ocirc" => Some("\u{00F4}"),
        "ouml" => Some("\u{00F6}"),
        "otilde" => Some("\u{00F5}"),
        "uacute" => Some("\u{00FA}"),
        "ugrave" => Some("\u{00F9}"),
        "ucirc" => Some("\u{00FB}"),
        "uuml" => Some("\u{00FC}"),
        "Ntilde" => Some("\u{00D1}"),
        "ntilde" => Some("\u{00F1}"),
        "Yacute" => Some("\u{00DD}"),
        "Yuml" => Some("\u{0178}"),
        "yacute" => Some("\u{00FD}"),
        "yuml" => Some("\u{00FF}"),
        _ => None,
    }
}
