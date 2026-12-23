import { forwardReading } from "../../readings/_forward.js";

export async function POST(request) {
  return forwardReading(request, "/workflow/recordings/left-out", {
    failed: "Your choice was not saved, because something went wrong in the app. Try again.",
    unsure: "The app did not answer in time, so it is not known whether your choice was saved. Reload the page to see it.",
  });
}
