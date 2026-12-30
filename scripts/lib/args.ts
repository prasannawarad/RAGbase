/**
 * Value of `--name value` or `--name=value`. A flag given without a value is an error: silently falling
 * back to the default would run the command against a target the caller did not ask for.
 */
export function argValue(name: string, fallback: string, argv: string[] = process.argv): string {
  const i = argv.findIndex((a) => a === `--${name}` || a.startsWith(`--${name}=`));
  if (i === -1) return fallback;
  const value = argv[i] === `--${name}` ? argv[i + 1] : argv[i]!.slice(name.length + 3);
  if (!value || value.startsWith("--")) throw new Error(`--${name} needs a value`);
  return value;
}
