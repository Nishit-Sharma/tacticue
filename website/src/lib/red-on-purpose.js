import { useState } from "react";

export function useRed(on) {
  if (on) useState(0);
}
