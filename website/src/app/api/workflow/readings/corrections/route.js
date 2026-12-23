import { forwardReading } from "../_forward.js";

export async function POST(request) {
  return forwardReading(request, "/workflow/readings/corrections", {
    failed: "The correction was not saved, because something went wrong in the app. Try again.",
    unsure: "The app did not answer in time, so the correction may or may not be saved.",
  });
}
