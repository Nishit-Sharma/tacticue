// Next.js answers an address it cannot decode, such as one with a lone %, before any page of the app runs. It shows this.
export default function ErrorPage({ statusCode }) {
  return (
    <main style={{ padding: "2rem", fontFamily: "system-ui, sans-serif" }}>
      <h1>{statusCode === 400 ? "This address is not readable" : "This page could not be shown"}</h1>
      <p>
        {statusCode === 400 ? "A part of it is missing or was changed, for example a team name with a lone % sign. " : "Something went wrong in the app. "}
        <a href="/upload">Go to your batches</a> and open the page from there.
      </p>
    </main>
  );
}

ErrorPage.getInitialProps = ({ res, err }) => ({ statusCode: res?.statusCode ?? err?.statusCode ?? 404 });
