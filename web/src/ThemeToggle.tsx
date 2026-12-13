import { ActionIcon, useComputedColorScheme, useMantineColorScheme } from "@mantine/core";
import { useLocale } from "./locale";

export function ThemeToggle() {
  const { t } = useLocale();
  const { toggleColorScheme } = useMantineColorScheme();
  const dark = useComputedColorScheme("light") === "dark";
  const label = dark ? t.lightTheme : t.darkTheme;

  return (
    <ActionIcon
      ml="auto"
      size="lg"
      variant="subtle"
      color="white"
      onClick={toggleColorScheme}
      aria-label={label}
      title={label}
    >
      <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor"
        strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
        {dark ? (
          <>
            <circle cx="12" cy="12" r="4" />
            <path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5" />
          </>
        ) : (
          <path d="M21 13A9 9 0 0 1 11 3a9 9 0 1 0 10 10Z" />
        )}
      </svg>
    </ActionIcon>
  );
}
