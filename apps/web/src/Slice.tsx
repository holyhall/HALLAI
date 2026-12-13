import {useEffect,useState} from 'react'
import {Candles,type Bar} from './Chart'
export function Slice(){
 const [bars,setBars]=useState<Bar[]>([])
 const [error,setError]=useState('')
 useEffect(()=>{fetch('/api/datasets').then(r=>r.json()).then(async a=>{if(a[0])setBars(await fetch('/api/bars/'+a[0].id).then(r=>r.json()))}).catch(e=>setError(String(e)))},[])
 return <main><h1>HALL QUANT LAB · PAPER</h1>{error||<Candles bars={bars}/>}</main>
}
