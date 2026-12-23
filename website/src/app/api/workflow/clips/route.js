import { forwardReading } from "../readings/_forward.js";

export async function POST(request) {
  return forwardReading(request, "/workflow/clips", {
    failed: "The clip could not be made, because something went wrong in the app.",
    unsure: "The app did not answer in time, so there is no clip yet.",
  });
}
