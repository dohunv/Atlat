// Clip only the two radar panes. Their origin moves with Leaflet when the map pans.
function createRadarDivider(map, overlay, handle, paneNames) {
  const [before, during] = paneNames.map(name => map.getPane(name));
  let percent = 50;

  function clipPanes() {
    const size = map.getSize();
    const origin = map.containerPointToLayerPoint([0, 0]);
    const split = origin.x + size.x * percent / 100;
    const bottom = origin.y + size.y;
    before.style.clip = `rect(${origin.y}px, ${split}px, ${bottom}px, ${origin.x}px)`;
    during.style.clip = `rect(${origin.y}px, ${origin.x+size.x}px, ${bottom}px, ${split}px)`;
  }
  function setPercent(value) {
    percent = Math.round(Math.max(0, Math.min(100, value)) * 10) / 10;
    overlay.style.setProperty('--split', percent+'%');
    handle.setAttribute('aria-valuenow', percent);
    handle.setAttribute('aria-valuetext', `Ảnh trước lũ chiếm ${percent}% chiều rộng bản đồ`);
    clipPanes();
  }
  function drag(event) {
    const rect = overlay.getBoundingClientRect();
    if (rect.width) setPercent(100 * (event.clientX-rect.left) / rect.width);
  }
  L.DomEvent.disableClickPropagation(handle);
  handle.addEventListener('pointerdown', event => {
    if (!event.isPrimary || event.button !== 0) return;
    event.preventDefault();
    event.stopPropagation();
    handle.focus({preventScroll:true});
    handle.setPointerCapture(event.pointerId);
    drag(event);
  });
  handle.addEventListener('pointermove', event => {
    if (handle.hasPointerCapture(event.pointerId)) drag(event);
  });
  handle.addEventListener('keydown', event => {
    const next = {ArrowLeft:percent-1, ArrowRight:percent+1, Home:0, End:100};
    if (!(event.key in next)) return;
    event.preventDefault();
    event.stopPropagation();
    setPercent(next[event.key]);
  });

  return function setComparison(enabled) {
    overlay.hidden = !enabled;
    map.off('move resize viewreset', clipPanes);
    if (enabled) {
      map.on('move resize viewreset', clipPanes);
      setPercent(percent);
    } else {
      before.style.clip = during.style.clip = '';
    }
  };
}

// Leaflet world pixels at zoom zero. Each block spans at most 8 × 8 UTM cells.
function createMeshLayer(mesh) {
  const n = mesh.size;
  const blocks = mesh.corners.map((p, i) => ({
    p, flags: atob(mesh.blocks[i]),
    left: Math.min(p[0], p[2], p[4], p[6]), right: Math.max(p[0], p[2], p[4], p[6]),
    top: Math.min(p[1], p[3], p[5], p[7]), bottom: Math.max(p[1], p[3], p[5], p[7])
  }));
  const layer = L.gridLayer({pane: 'meshPane', noWrap: true, updateWhenIdle: true});
  layer.mode = 'cells';
  layer.createTile = function(coords) {
    const tile = document.createElement('canvas'), size = this.getTileSize().x;
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    tile.width = tile.height = size * ratio;
    const ctx = tile.getContext('2d');
    ctx.scale(ratio, ratio);
    const scale = 2 ** coords.z, ox = coords.x * size, oy = coords.y * size;
    const links = this.mode === 'links';
    ctx.strokeStyle = '#763909';
    ctx.fillStyle = '#633009';
    ctx.lineWidth = coords.z < 11 ? 0.35 : 1;
    for (const b of blocks) {
      const pad=3+scale*Math.max(b.right-b.left,b.bottom-b.top)/n;
      if (scale*b.left > ox+size+pad || scale*b.right < ox-pad ||
          scale*b.top > oy+size+pad || scale*b.bottom < oy-pad) continue;
      const p = b.p.map((v,i) => scale*v - (i % 2 ? oy : ox));
      function point(x,y) {
        const u=x/n, v=y/n;
        return [(1-v)*(p[0]+u*(p[2]-p[0]))+v*(p[4]+u*(p[6]-p[4])),
                (1-v)*(p[1]+u*(p[3]-p[1]))+v*(p[5]+u*(p[7]-p[5]))];
      }
      function line(x,y,xx,yy) {
        ctx.moveTo(...point(x,y)); ctx.lineTo(...point(xx,yy));
      }
      ctx.beginPath();
      for (let k=0;k<b.flags.length;k++) {
        const f=b.flags.charCodeAt(k);
        if (!f) continue;
        const x=k%n, y=Math.floor(k/n);
        if (links) {
          if (f & 2) line(x+.5,y+.5,x+1.5,y+.5);
          if (f & 4) line(x+.5,y+.5,x+.5,y+1.5);
          if (coords.z >= 13) {
            const [cx,cy]=point(x+.5,y+.5);
            ctx.fillRect(cx-1.6,cy-1.6,3.2,3.2);
          }
        } else {
          line(x+1,y,x+1,y+1); line(x,y+1,x+1,y+1);
          if (f & 8) line(x,y,x,y+1);
          if (f & 16) line(x,y,x+1,y);
        }
      }
      ctx.stroke();
    }
    return tile;
  };
  return layer;
}

function createFlowLayer(map, collection) {
  // Use the very same downstream-ordered OSM vertices that Leaflet draws.
  const lines=collection.features.map(f=>({
    sites:f.properties.sites,points:f.geometry.coordinates.map(([lng,lat])=>map.project([lat,lng],0))
  }));
  const layer=L.layerGroup();
  let site='';
  layer.setSite=code=>{site=code;if(map.hasLayer(layer))update()};
  function update() {
    layer.clearLayers();
    const z=map.getZoom(), scale=2**z, bounds=map.getPixelBounds().pad(.05);
    const placed=[];
    for (const line of lines) {
      if(site && !line.sites.includes(site))continue;
      const points=line.points;
      const pieces=points.slice(1).map((p,i)=>p.distanceTo(points[i])*scale);
      const length=pieces.reduce((a,b)=>a+b,0);
      if (length < 12) continue;
      const count=Math.max(1,Math.floor(length/90));
      let distance=0, j=0;
      for (let i=0;i<pieces.length;i++) {
        const span=pieces[i], a=points[i], b=points[i+1];
        while (span && j<count && (j+.5)*length/count <= distance+span) {
          const t=((j+.5)*length/count-distance)/span;
          const at=a.add(b.subtract(a).multiplyBy(t)).multiplyBy(scale);
          j++;
          if (!bounds.contains(at) || placed.some(p=>p.distanceTo(at)<40)) continue;
          placed.push(at);
          const angle=Math.atan2(b.y-a.y,b.x-a.x)*180/Math.PI;
          const icon=L.divIcon({className:site?'flow-arrow selected-flow':'flow-arrow',iconSize:[16,16],iconAnchor:[8,8],
            html:'<i style="transform:rotate('+angle+'deg)">➤</i>'});
          L.marker(map.unproject(at,z),{icon,pane:'flowPane',interactive:false,keyboard:false}).addTo(layer);
        }
        distance+=span;
      }
    }
  }
  layer.on('add',()=>{update();map.on('moveend',update);});
  layer.on('remove',()=>{map.off('moveend',update);layer.clearLayers();});
  return layer;
}
