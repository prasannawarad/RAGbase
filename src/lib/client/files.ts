/** Read a file input's selection and reset it, so choosing the same file again still fires `change`. */
export function takeFiles(input: HTMLInputElement): File[] {
  const files = Array.from(input.files ?? []);
  input.value = "";
  return files;
}
