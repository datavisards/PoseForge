import React, { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";

export default function Gallery() {
  const [people, setPeople] = useState([]);
  const navigate = useNavigate();
  const API = process.env.REACT_APP_API_BASE || "http://localhost:8000";

  useEffect(() => {
    fetch(`${API}/people`)
      .then(res => res.json())
      .then(data => setPeople(Array.isArray(data) ? data : []));
  }, [API]);

  const openPerson = (personId) => {
    navigate(`/viewer/${personId}`);
  };

  return (
    <div style={{
      background: "black",
      minHeight: "100vh",
      padding: "40px",
      color: "#b7ff9a"
    }}>
      <h1>Detected Players</h1>

      <div style={{
        display: "grid",
        gridTemplateColumns: "repeat(auto-fill, minmax(220px, 1fr))",
        gap: "24px",
        marginTop: "40px"
      }}>
        {people.map(person => (
          <div
            key={person}
            onClick={() => openPerson(person)}
            style={{
              border: "2px solid #b7ff9a",
              padding: "30px",
              cursor: "pointer",
              textAlign: "center",
              borderRadius: "12px",
              boxShadow: "0 0 20px rgba(183,255,154,0.3)"
            }}
          >
            <h3>{person.toUpperCase()}</h3>
            <p>Click to analyze</p>
          </div>
        ))}
      </div>
    </div>
  );
}
