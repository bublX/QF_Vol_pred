import { createContext, useContext } from "react";
import { ru, en } from "./messages";

export type Language = "ru" | "en";
export const LanguageContext = createContext<Language>("ru");

function makeLocale(language: Language) {
  const date = { month: "short", day: "numeric", timeZone: "UTC" } as const;
  const short = new Intl.DateTimeFormat(language, date);
  const month = new Intl.DateTimeFormat(language, {
    month: "short", year: "numeric", timeZone: "UTC",
  });
  const full = new Intl.DateTimeFormat(language, { ...date, year: "numeric" });

  const formats = { short, month, full };

  return {
    language,
    t: language === "ru" ? ru : en,
    formatDate(value: string, style: keyof typeof formats = "full") {
      return formats[style].format(new Date(value + "T00:00:00Z"));
    },
    scoreFormat: new Intl.NumberFormat(language, { minimumFractionDigits: 3, maximumFractionDigits: 3 }),
    chartFormat: new Intl.NumberFormat(language, { minimumFractionDigits: 2, maximumFractionDigits: 2 }),
    improvementFormat: new Intl.NumberFormat(language, {
      style: "percent", maximumFractionDigits: 1, signDisplay: "exceptZero",
    }),
  };
}

const locales = { ru: makeLocale("ru"), en: makeLocale("en") };

export function useLocale() {
  return locales[useContext(LanguageContext)];
}
