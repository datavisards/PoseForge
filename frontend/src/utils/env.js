// Reads a Create React App build-time env var, trimmed.
export const readClientEnv = (key) => {
  const value = process.env[key];
  return typeof value === "string" ? value.trim() : "";
};
